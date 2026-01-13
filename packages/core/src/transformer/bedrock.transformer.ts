import {
  BedrockRuntimeClient,
  ConverseCommand,
  ConverseStreamCommand,
  Message,
  ContentBlock,
  ToolConfiguration,
} from "@aws-sdk/client-bedrock-runtime";
import { fromNodeProviderChain } from "@aws-sdk/credential-providers";
import { NodeHttpHandler } from "@smithy/node-http-handler";
import { HttpsProxyAgent } from "https-proxy-agent";
import { LLMProvider, UnifiedChatRequest, UnifiedMessage, UnifiedTool } from "../types/llm";
import { Transformer, TransformerContext, TransformerOptions } from "../types/transformer";
import { v4 as uuidv4 } from "uuid";

export class BedrockTransformer implements Transformer {
  static TransformerName = "Bedrock";
  name = "Bedrock";
  private region: string;
  private profile?: string;
  logger?: any;
  private lastRequestHash?: string;
  private consecutiveErrorCount: number = 0;

  constructor(private readonly options?: TransformerOptions) {
    this.region = this.options?.region || process.env.AWS_REGION || "us-east-1";
    this.profile = this.options?.profile || process.env.AWS_PROFILE;
  }

  async transformRequestIn(
    request: UnifiedChatRequest,
    provider: LLMProvider,
    context: TransformerContext
  ): Promise<Record<string, any>> {
    const currentHash = Buffer.from(JSON.stringify(request.messages)).toString("base64").substring(0, 100);
    if (this.lastRequestHash === currentHash && this.consecutiveErrorCount > 2) {
      this.logger?.error({ hash: currentHash }, "Loop detected: Same request failing multiple times.");
      throw new Error("Loop detected: The model is stuck in a retry loop with validation errors. Please check your prompt or tool usage.");
    }

    const credentials = await this.getCredentials();

    // Setup proxy if configured
    const httpsProxy = context.req?.server?.configService?.getHttpsProxy();
    let requestHandler: NodeHttpHandler | undefined;

    if (httpsProxy) {
      this.logger?.info({ proxy: httpsProxy }, "Using proxy for Bedrock request");
      requestHandler = new NodeHttpHandler({
        httpsAgent: new HttpsProxyAgent(httpsProxy),
      });
    }

    const client = new BedrockRuntimeClient({
      region: this.region,
      credentials,
      endpoint: provider.baseUrl && provider.baseUrl.startsWith("http") ? provider.baseUrl : undefined,
      requestHandler,
    });

    try {
      const input = this.convertToBedrockInput(request);
      
      if (request.stream) {
        const command = new ConverseStreamCommand(input);
        const response = await client.send(command);
        if (!response.stream) throw new Error("No stream received from Bedrock");

        this.lastRequestHash = currentHash;
        this.consecutiveErrorCount = 0;

        const anthropicStream = this.convertBedrockStreamToAnthropic(response.stream, request.model, request.tools);
        return {
          isCustomResponse: true,
          response: new Response(anthropicStream, {
            headers: {
              "Content-Type": "text/event-stream",
              "Cache-Control": "no-cache",
              "Connection": "keep-alive",
            },
          }),
        };
      } else {
        const command = new ConverseCommand(input);
        const response = await client.send(command);
        this.lastRequestHash = currentHash;
        this.consecutiveErrorCount = 0;

        const anthropicResponse = this.convertBedrockResponseToAnthropic(response, request.model, request.tools);
        return {
          isCustomResponse: true,
          response: new Response(JSON.stringify(anthropicResponse), {
            headers: { "Content-Type": "application/json" },
          }),
        };
      }
    } catch (error: any) {
      if (error.name === "ValidationException") {
        this.lastRequestHash = currentHash;
        this.consecutiveErrorCount++;
        this.logger?.warn({
          error: error.message,
          count: this.consecutiveErrorCount
        }, "Bedrock ValidationException encountered");
      }
      throw error;
    }
  }

  private async getCredentials() {
    try {
      return await fromNodeProviderChain({ profile: this.profile })();
    } catch (error) {
      this.logger?.error("Failed to get AWS credentials", error);
      throw new Error("AWS credentials not found. Please configure AWS CLI or environment variables.");
    }
  }

  private convertToBedrockInput(request: UnifiedChatRequest): any {
    const systemText = this.extractSystemText(request);
    const anthropicMessages = request.messages.filter(m => m.role !== "system");
    
    const rawBedrockMessages = anthropicMessages.map(m => ({
      role: (m.role === "assistant") ? "assistant" : "user",
      content: this.convertAnthropicContentToBedrock(m),
      originalRole: m.role
    }));

    const finalMessages: Message[] = [];
    let i = 0;
    while (i < rawBedrockMessages.length) {
      let currentMsg = rawBedrockMessages[i];
      let role = currentMsg.role as "user" | "assistant";
      let content: ContentBlock[] = [...currentMsg.content];
      let j = i + 1;
      while (j < rawBedrockMessages.length && rawBedrockMessages[j].role === role) {
        content.push(...rawBedrockMessages[j].content);
        j++;
      }
      i = j;

      if (role === "assistant" && content.some(b => b.toolUse)) {
        const toolUseIds = content.filter(b => b.toolUse).map(b => b.toolUse!.toolUseId!);
        const toolResults: ContentBlock[] = [];
        let nextUserContent: ContentBlock[] = [];
        let k = i;
        const usedIndices = new Set<number>();
        while (k < rawBedrockMessages.length) {
          const lookaheadMsg = rawBedrockMessages[k];
          const results = lookaheadMsg.content.filter(b => b.toolResult && toolUseIds.includes(b.toolResult.toolUseId!));
          if (results.length > 0) {
            toolResults.push(...results);
            usedIndices.add(k);
          }
          if (lookaheadMsg.role === "assistant") break;
          if (lookaheadMsg.role === "user") {
            const nonResultContent = lookaheadMsg.content.filter(b => !b.toolResult);
            nextUserContent.push(...nonResultContent);
            usedIndices.add(k);
          }
          k++;
        }
        finalMessages.push({ role: "assistant", content });
        const combinedUserContent = [...toolResults, ...nextUserContent];
        if (combinedUserContent.length === 0) {
          combinedUserContent.push({ text: "I have processed the request." });
        }
        finalMessages.push({ role: "user", content: combinedUserContent });
        while (usedIndices.has(i)) i++;
      } else {
        if (finalMessages.length > 0 && finalMessages[finalMessages.length - 1].role === role) {
          finalMessages[finalMessages.length - 1].content!.push(...content);
        } else {
          finalMessages.push({ role, content });
        }
      }
    }

    if (finalMessages.length > 0 && finalMessages[0].role === "assistant") {
      finalMessages.unshift({ role: "user", content: [{ text: "Hello" }] });
    }

    const alternatingMessages: Message[] = [];
    finalMessages.forEach(m => {
      const validContent = m.content?.filter(b => b.text === undefined || b.text.trim().length > 0);
      if (!validContent || validContent.length === 0) return;
      if (alternatingMessages.length > 0 && alternatingMessages[alternatingMessages.length - 1].role === m.role) {
        alternatingMessages[alternatingMessages.length - 1].content!.push(...validContent);
      } else {
        alternatingMessages.push({ role: m.role as any, content: validContent });
      }
    });

    const toolConfig: ToolConfiguration | undefined = request.tools ? {
      tools: request.tools.map(t => ({
        toolSpec: {
          name: t.function.name,
          description: t.function.description,
          inputSchema: { json: t.function.parameters }
        }
      })),
      toolChoice: request.model.includes("deepseek") ? { auto: {} } : (request.tool_choice === "auto" || !request.tool_choice ? { auto: {} } : { any: {} })
    } : undefined;

    const input: any = {
      modelId: request.model,
      messages: alternatingMessages,
      system: systemText ? [{ text: systemText }] : undefined,
      inferenceConfig: { 
        maxTokens: request.max_tokens && request.max_tokens > 8192 ? 8192 : request.max_tokens, 
        temperature: request.temperature 
      },
      toolConfig,
    };

    if (request.reasoning && request.reasoning.max_tokens && !(request.model.includes("deepseek") && request.tools)) {
      input.additionalModelRequestFields = { thinking: { type: "enabled", budget_tokens: request.reasoning.max_tokens } };
    }

    return input;
  }

  private extractSystemText(request: UnifiedChatRequest): string {
    let systemText = "";
    request.messages.forEach((msg) => {
      if (msg.role === "system") {
        if (typeof msg.content === "string") systemText += msg.content + "\n";
        else if (Array.isArray(msg.content)) msg.content.forEach((c: any) => { if (c.type === "text") systemText += c.text + "\n"; });
      }
    });
    return systemText.trim();
  }

  private convertAnthropicContentToBedrock(msg: UnifiedMessage): ContentBlock[] {
    const blocks: ContentBlock[] = [];
    if (typeof msg.content === "string") {
      if (msg.content.trim()) blocks.push({ text: msg.content });
    } else if (Array.isArray(msg.content)) {
      msg.content.forEach((c: any) => {
        if (c.type === "text") {
          if (c.text?.trim()) blocks.push({ text: c.text });
        } else if (c.type === "image_url" || c.type === "image") {
          const source = c.image_url?.url || c.source?.data;
          if (source) {
            const base64Data = source.includes(",") ? source.split(",")[1] : source;
            const format = (c.media_type || c.source?.media_type || "image/jpeg").split("/")[1] || "jpeg";
            blocks.push({ image: { format: format as any, source: { bytes: Buffer.from(base64Data, "base64") } } } as any);
          }
        } else if (c.type === "tool_use") {
          blocks.push({ toolUse: { toolUseId: c.id, name: c.name, input: c.input } });
        } else if (c.type === "tool_result") {
          const innerContent = Array.isArray(c.content)
            ? c.content.map((item: any) => {
                if (item.type === "text") return { text: item.text };
                if (item.type === "image") {
                  const format = (item.source?.media_type || "image/jpeg").split("/")[1] || "jpeg";
                  return { image: { format: format as any, source: { bytes: Buffer.from(item.source?.data, "base64") } } };
                }
                return { text: typeof item === "string" ? item : JSON.stringify(item) };
              })
            : [{ text: typeof c.content === "string" ? c.content : JSON.stringify(c.content) }];
          blocks.push({ toolResult: { toolUseId: c.tool_use_id, content: innerContent, status: c.is_error ? "error" : "success" } });
        } else if (c.type === "thinking") {
          blocks.push({ reasoningContent: { reasoningText: { text: c.thinking, signature: c.signature } } as any });
        }
      });
    }
    if (msg.role === "assistant" && msg.tool_calls) {
      msg.tool_calls.forEach((tc: any) => {
        if (!blocks.some(bc => bc.toolUse?.toolUseId === tc.id)) {
          blocks.push({ toolUse: { toolUseId: tc.id, name: tc.function.name, input: typeof tc.function.arguments === "string" ? JSON.parse(tc.function.arguments) : tc.function.arguments } });
        }
      });
    }
    return blocks;
  }

  private convertBedrockStreamToAnthropic(bedrockStream: any, model: string, availableTools?: UnifiedTool[]): ReadableStream {
    const messageId = `msg_bedrock_${uuidv4()}`;
    const encoder = new TextEncoder();
    const logger = this.logger;

    return new ReadableStream({
      async start(controller) {
        const enqueue = (event: string, data: any) => {
          try {
            const payload = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
            if (logger) {
              logger.debug({ event, data }, `SSE Enqueue`);
            }
            controller.enqueue(encoder.encode(payload));
          } catch (e) {
            if (logger) {
              logger.error({ error: e, event }, `SSE Enqueue failed`);
            }
          }
        };

        const recoverToolName = (partialJson: string): string | null => {
          if (!availableTools || availableTools.length === 0) return null;
          for (const tool of availableTools) {
            const params = Object.keys(tool.function.parameters.properties || {});
            for (const param of params) {
              if (partialJson.includes(`"${param}"`)) return tool.function.name;
            }
          }
          return null;
        };

        enqueue("message_start", {
          type: "message_start",
          message: { id: messageId, type: "message", role: "assistant", content: [], model, stop_reason: null, stop_sequence: null, usage: { input_tokens: 0, output_tokens: 0 } },
        });

        let currentContentIndex = 0;
        let indexOffset = 0;
        let totalInputTokens = 0;
        let totalOutputTokens = 0;
        let finalStopReason = "end_turn";
        let hasStartedAnyContentBlock = false;
        let isThinking = false;
        let textBuffer = "";
        let fullResponseText = ""; // Added to collect full response text
        let pendingToolUseStart: any = null;
        const isTagBasedToolUse = model.includes("kimi") || model.includes("moonshot");

        try {
          for await (const chunk of bedrockStream) {
            if (logger) {
              logger.trace({ chunk }, "Bedrock raw chunk");
            }

            if (chunk.contentBlockStart) {
              const start = chunk.contentBlockStart.start;
              if (isTagBasedToolUse && start.toolUse) continue;
              const index = (chunk.contentBlockStart.index ?? currentContentIndex) + indexOffset;
              currentContentIndex = index;
              hasStartedAnyContentBlock = true;

              if (start.toolUse) {
                const name = start.toolUse.name;
                const startEvent = { 
                  type: "content_block_start", 
                  index, 
                  content_block: { type: "tool_use", id: start.toolUse.toolUseId, name, input: {} } 
                };
                if ((name.startsWith("tc_") || name.startsWith("tooluse_")) && availableTools) {
                  pendingToolUseStart = startEvent;
                } else {
                  enqueue("content_block_start", startEvent);
                }
              } else if (start.reasoningContent) {
                enqueue("content_block_start", { type: "content_block_start", index, content_block: { type: "thinking", thinking: "" } });
              } else {
                const type = isTagBasedToolUse ? "thinking" : "text";
                enqueue("content_block_start", { type: "content_block_start", index, content_block: { type, [type]: "" } });
                if (isTagBasedToolUse) isThinking = true;
              }
            }

            if (chunk.contentBlockDelta) {
              const delta = chunk.contentBlockDelta.delta;
              if (isTagBasedToolUse && delta.toolUse) continue;
              const index = (chunk.contentBlockDelta.index ?? currentContentIndex) + indexOffset;
              currentContentIndex = index;

              if (!hasStartedAnyContentBlock && !isTagBasedToolUse) {
                const type = delta.reasoningContent ? "thinking" : "text";
                enqueue("content_block_start", { type: "content_block_start", index, content_block: { type, [type]: "" } });
                if (isTagBasedToolUse && type === "text") isThinking = true;
                hasStartedAnyContentBlock = true;
              }

              if (delta.reasoningContent?.text) {
                enqueue("content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: delta.reasoningContent.text } });
                continue;
              }

              if (delta.text) {
                textBuffer += delta.text;
                fullResponseText += delta.text;
                if (isTagBasedToolUse) {
                  const toolSectionBeginTag = "<|tool_calls_section_begin|>";
                  const toolSectionEndTag = "<|tool_calls_section_end|>";
                  const toolCallBeginTag = "<|tool_call_begin|>";
                  const toolCallArgumentBeginTag = "<|tool_call_argument_begin|>";
                  const toolCallEndTag = "<|tool_call_end|>";

                  let lastLen = -1;
                  while (textBuffer.length > 0 && textBuffer.length !== lastLen) {
                    lastLen = textBuffer.length;
                    if (isThinking) {
                      const sIdx = textBuffer.indexOf(toolSectionBeginTag);
                      const cIdx = textBuffer.indexOf(toolCallBeginTag);
                      const startIdx = (sIdx !== -1 && cIdx !== -1) ? Math.min(sIdx, cIdx) : (sIdx !== -1 ? sIdx : cIdx);
                      if (startIdx !== -1) {
                        const txt = textBuffer.substring(0, startIdx);
                        if (txt) {
                          const type = isThinking ? "thinking_delta" : "text_delta";
                          enqueue("content_block_delta", { 
                            type: "content_block_delta", 
                            index: currentContentIndex, 
                            delta: { type, [type.replace("_delta", "")]: txt } 
                          });
                        }
                        enqueue("content_block_stop", { type: "content_block_stop", index: currentContentIndex });
                        currentContentIndex++; indexOffset++; isThinking = false; hasStartedAnyContentBlock = false;
                        textBuffer = textBuffer.substring(startIdx + (startIdx === sIdx ? toolSectionBeginTag.length : 0));
                      } else {
                        const partialMatch = textBuffer.match(/<\|?t?o?o?l?_?c?a?l?l?s?_?s?e?c?t?i?o?n?_?b?e?g?i?n\|?$/) || 
                                           textBuffer.match(/<\|?t?o?o?l?_?c?a?l?l?_?b?e?g?i?n\|?$/);
                        if (partialMatch && partialMatch.index !== undefined) {
                          const safe = textBuffer.substring(0, partialMatch.index);
                          if (safe) {
                            const type = isThinking ? "thinking_delta" : "text_delta";
                            enqueue("content_block_delta", { 
                              type: "content_block_delta", 
                              index: currentContentIndex, 
                              delta: { type, [type.replace("_delta", "")]: safe } 
                            });
                          }
                          textBuffer = textBuffer.substring(partialMatch.index); break;
                        } else {
                          const type = isThinking ? "thinking_delta" : "text_delta";
                          enqueue("content_block_delta", { 
                            type: "content_block_delta", 
                            index: currentContentIndex, 
                            delta: { type, [type.replace("_delta", "")]: textBuffer } 
                          });
                          textBuffer = "";
                        }
                      }
                    } else {
                      const cIdx = textBuffer.indexOf(toolCallBeginTag);
                      const eIdx = textBuffer.indexOf(toolSectionEndTag);
                      if (cIdx !== -1) {
                        const aIdx = textBuffer.indexOf(toolCallArgumentBeginTag, cIdx);
                        const ceIdx = textBuffer.indexOf(toolCallEndTag, cIdx);
                        if (aIdx !== -1 && ceIdx !== -1) {
                          const name = textBuffer.substring(cIdx + toolCallBeginTag.length, aIdx).trim();
                          const args = textBuffer.substring(aIdx + toolCallArgumentBeginTag.length, ceIdx).trim();
                          let fName = name;
                          if (name.startsWith('tc_') || name.startsWith('tooluse_')) {
                            const recovered = recoverToolName(args);
                            if (recovered) fName = recovered;
                          } else {
                            const m = name.match(/(?:functions\.)?(\w+)(?::(\d+))?/);
                            if (m) fName = m[1];
                          }
                          let pArgs = {}; try { pArgs = JSON.parse(args); if (fName === 'Read' && pArgs['file'] && !pArgs['file_path']) { pArgs['file_path'] = pArgs['file']; delete pArgs['file']; } } catch(e){}
                          enqueue("content_block_start", { type: "content_block_start", index: currentContentIndex, content_block: { type: "tool_use", id: name.startsWith('tc_') ? name : `tc_bedrock_${uuidv4().substring(0, 8)}`, name: fName, input: {} } });
                          enqueue("content_block_delta", { type: "content_block_delta", index: currentContentIndex, delta: { type: "input_json_delta", partial_json: JSON.stringify(pArgs) } });
                          enqueue("content_block_stop", { type: "content_block_stop", index: currentContentIndex });
                          currentContentIndex++; indexOffset++; textBuffer = textBuffer.substring(ceIdx + toolCallEndTag.length);
                        } else break;
                      } else if (eIdx !== -1) {
                        textBuffer = textBuffer.substring(eIdx + toolSectionEndTag.length); isThinking = true; hasStartedAnyContentBlock = false; indexOffset++;
                      } else {
                        if (textBuffer.trim()) { enqueue("content_block_delta", { type: "content_block_delta", index: currentContentIndex, delta: { type: "text_delta", text: textBuffer } }); textBuffer = ""; } else break;
                      }
                    }
                  }
                } else {
                  let lastThinkLen = -1;
                  while (textBuffer.length > 0 && textBuffer.length !== lastThinkLen) {
                    lastThinkLen = textBuffer.length;
                    if (!isThinking) {
                      const tIdx = textBuffer.indexOf("<think>");
                      if (tIdx !== -1) {
                        const pre = textBuffer.substring(0, tIdx);
                        if (pre) enqueue("content_block_delta", { type: "content_block_delta", index, delta: { type: "text_delta", text: pre } });
                        isThinking = true; textBuffer = textBuffer.substring(tIdx + 7);
                      } else {
                        const partialTagMatch = textBuffer.match(/<t?h?i?n?k?$/);
                        if (partialTagMatch && partialTagMatch.index !== undefined) {
                          const safe = textBuffer.substring(0, partialTagMatch.index);
                          if (safe) enqueue("content_block_delta", { type: "content_block_delta", index, delta: { type: "text_delta", text: safe } });
                          textBuffer = textBuffer.substring(partialTagMatch.index); break;
                        } else {
                          enqueue("content_block_delta", { type: "content_block_delta", index, delta: { type: "text_delta", text: textBuffer } });
                          textBuffer = "";
                        }
                      }
                    } else {
                      const eIdx = textBuffer.indexOf("</think>");
                      if (eIdx !== -1) {
                        const thk = textBuffer.substring(0, eIdx);
                        if (thk) enqueue("content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: thk } });
                        isThinking = false; textBuffer = textBuffer.substring(eIdx + 8);
                      } else {
                        const partialTagMatch = textBuffer.match(/<(\/t?h?i?n?k?)?$/);
                        if (partialTagMatch && partialTagMatch.index !== undefined) {
                          const safe = textBuffer.substring(0, partialTagMatch.index);
                          if (safe) enqueue("content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: safe } });
                          textBuffer = textBuffer.substring(partialTagMatch.index); break;
                        } else {
                          enqueue("content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: textBuffer } });
                          textBuffer = "";
                        }
                      }
                    }
                  }
                }
              } else if (delta.toolUse) {
                if (isKimi) continue;

                if (pendingToolUseStart) {
                  const guessedName = recoverToolName(delta.toolUse.input || "");
                  if (guessedName) {
                    if (logger) logger.info({ original: pendingToolUseStart.content_block.name, recovered: guessedName }, "Recovered hallucinated tool name from arguments");
                    pendingToolUseStart.content_block.name = guessedName;
                  }
                  enqueue("content_block_start", pendingToolUseStart);
                  pendingToolUseStart = null;
                }

                enqueue("content_block_delta", {
                  type: "content_block_delta",
                  index: index,
                  delta: {
                    type: "input_json_delta",
                    partial_json: delta.toolUse.input,
                  },
                });
              }
            }

            if (chunk.contentBlockStop) {
              const index = (chunk.contentBlockStop.index ?? currentContentIndex) + indexOffset;
              
              if (pendingToolUseStart) {
                if (logger) logger.debug("Content block stopping but pendingToolUseStart still exists, enqueuing now");
                enqueue("content_block_start", pendingToolUseStart);
                pendingToolUseStart = null;
              }

              enqueue("content_block_stop", {
                type: "content_block_stop",
                index: index,
              });
              currentContentIndex = index + 1;
              hasStartedAnyContentBlock = false;
            }

            if (chunk.messageStop) {
              const stopReasonMapping: Record<string, string> = {
                end_turn: "end_turn",
                tool_use: "tool_use",
                max_tokens: "max_tokens",
                stop_sequence: "stop_sequence",
              };
              finalStopReason = 
                stopReasonMapping[chunk.messageStop.stopReason!] || "end_turn";
            }

            if (chunk.metadata?.usage) {
              totalInputTokens = chunk.metadata.usage.inputTokens || 0;
              totalOutputTokens = chunk.metadata.usage.outputTokens || 0;
              if (logger) {
                logger.info(
                  { input: totalInputTokens, output: totalOutputTokens },
                  "Bedrock Usage"
                );
              }
            }
          }

          // Finalize stream
          if (logger) {
            logger.info({ textLength: fullResponseText.length }, "Stream complete");
          }

          enqueue("message_delta", {
            type: "message_delta",
            delta: {
              stop_reason: finalStopReason,
              stop_sequence: null,
            },
            usage: {
              input_tokens: totalInputTokens,
              output_tokens: totalOutputTokens,
            },
          });

          enqueue("message_stop", { type: "message_stop" });
          controller.close();
        } catch (error) {
          if (logger) {
            logger.error({ error }, "Bedrock stream error");
          }
          controller.error(error);
        }
      },
    });
  }

  private convertBedrockResponseToAnthropic(response: any, model: string, availableTools?: UnifiedTool[]): Record<string, any> {
    const messageId = `msg_bedrock_${uuidv4()}`;
    const outputMessage = response.output?.message;
    
    const content: any[] = [];
    if (outputMessage?.content) {
      outputMessage.content.forEach((block: any) => {
        if (block.reasoningContent?.reasoningText?.text) {
          content.push({ 
            type: "thinking", 
            thinking: block.reasoningContent.reasoningText.text,
            signature: block.reasoningContent.reasoningText.signature
          });
        }
        if (block.text) {
          let text = block.text;
          let currentIsThinking = false;
          while (text.length > 0) {
            if (!currentIsThinking) {
              const thinkStartIdx = text.indexOf("<think>");
              if (thinkStartIdx !== -1) {
                const beforeThink = text.substring(0, thinkStartIdx);
                if (beforeThink.trim()) {
                  content.push({ type: "text", text: beforeThink });
                }
                currentIsThinking = true;
                text = text.substring(thinkStartIdx + 7);
              } else {
                content.push({ type: "text", text: text });
                break;
              }
            } else {
              const thinkEndIdx = text.indexOf("</think>");
              if (thinkEndIdx !== -1) {
                const thinkingContent = text.substring(0, thinkEndIdx);
                if (thinkingContent.trim()) {
                  content.push({ type: "thinking", thinking: thinkingContent });
                }
                currentIsThinking = false;
                text = text.substring(thinkEndIdx + 8);
              } else {
                content.push({ type: "thinking", thinking: text });
                break;
              }
            }
          }
        } else if (block.toolUse) {
          content.push({
            type: "tool_use",
            id: block.toolUse.toolUseId,
            name: block.toolUse.name,
            input: block.toolUse.input
          });
        }
      });
    }

    const stopReasonMapping: Record<string, string> = {
      end_turn: "end_turn",
      tool_use: "tool_use",
      max_tokens: "max_tokens",
      stop_sequence: "stop_sequence",
    };

    return {
      id: messageId,
      type: "message",
      role: "assistant",
      model: model,
      content: content,
      stop_reason: stopReasonMapping[response.stopReason] || "end_turn",
      stop_sequence: null,
      usage: {
        input_tokens: response.usage?.inputTokens || 0,
        output_tokens: response.usage?.outputTokens || 0,
      },
    };
  }
}
