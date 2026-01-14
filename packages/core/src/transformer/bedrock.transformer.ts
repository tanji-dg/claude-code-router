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
          blocks.push({ reasoningContent: { reasoningText: { text: c.thinking, signature: c.signature } } } as any);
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
        let anthropicIndex = 0;
        let isBlockStarted = false;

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

        const anthropicStart = (content_block: any) => {
          if (isBlockStarted) anthropicStop();
          enqueue("content_block_start", { type: "content_block_start", index: anthropicIndex, content_block });
          isBlockStarted = true;
        };

        const anthropicDelta = (delta: any) => {
          if (!isBlockStarted) {
            const type = delta.thinking || delta.type === "thinking_delta" ? "thinking" : "text";
            anthropicStart({ type, [type]: "" });
          }
          enqueue("content_block_delta", { type: "content_block_delta", index: anthropicIndex, delta });
        };

        const anthropicStop = () => {
          if (isBlockStarted) {
            enqueue("content_block_stop", { type: "content_block_stop", index: anthropicIndex });
            anthropicIndex++;
            isBlockStarted = false;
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

        let totalInputTokens = 0;
        let totalOutputTokens = 0;
        let finalStopReason = "end_turn";
        let isInsideToolSection = false;
        const isTagBasedToolUse = model.includes("kimi") || model.includes("moonshot");
        let isThinking = isTagBasedToolUse;
        let textBuffer = "";
        let fullResponseText = "";
        let pendingToolUseStart: any = null;

        const processKimiTags = () => {
          const toolSectionStartTag = "<|tool_calls_section_begin|>";
          const toolSectionEndTag = "<|tool_calls_section_end|>";
          const toolStartTag = "<|tool_call_begin|>";
          const toolArgStartTag = "<|tool_call_argument_begin|>";
          const toolEndTag = "<|tool_call_end|>";

          while (true) {
            if (!isInsideToolSection) {
              const sIdx = textBuffer.indexOf(toolSectionStartTag);
              const tStartIdx = textBuffer.indexOf(toolStartTag);
              const tagIdx = (sIdx !== -1 && tStartIdx !== -1) ? Math.min(sIdx, tStartIdx) : (sIdx !== -1 ? sIdx : tStartIdx);

              if (tagIdx !== -1) {
                const leadingText = textBuffer.substring(0, tagIdx);
                if (leadingText) {
                  if (!isBlockStarted) anthropicStart({ type: isThinking ? "thinking" : "text", [isThinking ? "thinking" : "text" ]: "" });
                  anthropicDelta({ type: isThinking ? "thinking_delta" : "text_delta", [isThinking ? "thinking_delta" : "text_delta" ]: leadingText });
                }
                
                anthropicStop();

                if (tagIdx === sIdx) {
                  textBuffer = textBuffer.substring(sIdx + toolSectionStartTag.length);
                  isInsideToolSection = true;
                } else {
                  isInsideToolSection = true; 
                  textBuffer = textBuffer.substring(tStartIdx);
                }
                continue;
              } else {
                const partialMatch = textBuffer.match(/<\|?t?o?o?l?_?c?a?l?l?s?_?s?e?c?t?i?o?n?_?b?e?g?i?n\|?$/) || 
                                   textBuffer.match(/<\|?t?o?o?l?_?c?a?l?_?b?e?g?i?n\|?$/);
                if (partialMatch && partialMatch.index !== undefined) {
                  const safe = textBuffer.substring(0, partialMatch.index);
                  if (safe) {
                    if (!isBlockStarted) anthropicStart({ type: isThinking ? "thinking" : "text", [isThinking ? "thinking" : "text" ]: "" });
                    anthropicDelta({ type: isThinking ? "thinking_delta" : "text_delta", [isThinking ? "thinking_delta" : "text_delta" ]: safe });
                  }
                  textBuffer = textBuffer.substring(partialMatch.index);
                  break;
                }

                if (textBuffer) {
                  if (!isBlockStarted) anthropicStart({ type: isThinking ? "thinking" : "text", [isThinking ? "thinking" : "text" ]: "" });
                  anthropicDelta({ type: isThinking ? "thinking_delta" : "text_delta", [isThinking ? "thinking_delta" : "text_delta" ]: textBuffer });
                  textBuffer = "";
                }
                break;
              }
            } else {
              const eIdx = textBuffer.indexOf(toolSectionEndTag);
              const tStartIdx = textBuffer.indexOf(toolStartTag);

              if (tStartIdx !== -1 && (eIdx === -1 || tStartIdx < eIdx)) {
                const argStartIdx = textBuffer.indexOf(toolArgStartTag, tStartIdx);
                const tEndIdx = textBuffer.indexOf(toolEndTag, tStartIdx);

                if (argStartIdx !== -1 && tEndIdx !== -1 && argStartIdx < tEndIdx) {
                  const toolRaw = textBuffer.substring(tStartIdx + toolStartTag.length, argStartIdx).trim();
                  const argsRaw = textBuffer.substring(argStartIdx + toolArgStartTag.length, tEndIdx).trim();

                  const parts = toolRaw.split(".");
                  const toolName = parts[parts.length - 1].split(":")[0];
                  const toolId = `tc_bedrock_${uuidv4().substring(0, 8)}`;

                  anthropicStart({ type: "tool_use", id: toolId, name: toolName, input: {} });
                  anthropicDelta({ type: "input_json_delta", partial_json: argsRaw });
                  anthropicStop();

                  textBuffer = textBuffer.substring(tEndIdx + toolEndTag.length);
                  continue;
                } else break;
              } else if (eIdx !== -1) {
                const leadingInTool = textBuffer.substring(0, eIdx);
                if (leadingInTool.trim()) {
                   if (!isBlockStarted) anthropicStart({ type: "text", text: "" });
                   anthropicDelta({ type: "text_delta", text: leadingInTool });
                }
                textBuffer = textBuffer.substring(eIdx + toolSectionEndTag.length);
                isThinking = false;
                isInsideToolSection = false;
                anthropicStop();
                continue;
              } else break;
            }
          }
        };

        try {
          for await (const chunk of bedrockStream) {
            if (logger) {
              logger.trace({ chunk }, "Bedrock raw chunk");
            }

            if (chunk.contentBlockStart) {
              const start = chunk.contentBlockStart.start;
              if (isTagBasedToolUse && start.toolUse) continue;
              
              if (start.toolUse) {
                const name = start.toolUse.name;
                const toolBlock = { type: "tool_use", id: start.toolUse.toolUseId, name, input: {} };
                if ((name.startsWith("tc_") || name.startsWith("tooluse_")) && availableTools) {
                  pendingToolUseStart = toolBlock;
                } else {
                  anthropicStart(toolBlock);
                }
              } else if (start.reasoningContent) {
                anthropicStart({ type: "thinking", thinking: "" });
              } else {
                const type = isTagBasedToolUse ? "thinking" : "text";
                anthropicStart({ type, [type]: "" });
              }
            }

            if (chunk.contentBlockDelta) {
              const delta = chunk.contentBlockDelta.delta;
              if (isTagBasedToolUse && delta.toolUse) continue;

              if (delta.reasoningContent?.text) {
                fullResponseText += delta.reasoningContent.text;
                if (isTagBasedToolUse) {
                  textBuffer += delta.reasoningContent.text;
                  processKimiTags();
                } else {
                  if (!isBlockStarted) anthropicStart({ type: "thinking", thinking: "" });
                  anthropicDelta({ type: "thinking_delta", thinking: delta.reasoningContent.text });
                }
                continue;
              }

              if (delta.text) {
                textBuffer += delta.text;
                fullResponseText += delta.text;
                if (isTagBasedToolUse) {
                  processKimiTags();
                } else {
                  let lastThinkLen = -1;
                  while (textBuffer.length > 0 && textBuffer.length !== lastThinkLen) {
                    lastThinkLen = textBuffer.length;
                    if (!isThinking) {
                      const tIdx = textBuffer.indexOf("<think>");
                      if (tIdx !== -1) {
                        const pre = textBuffer.substring(0, tIdx);
                        if (pre) {
                          if (!isBlockStarted) anthropicStart({ type: "text", text: "" });
                          anthropicDelta({ type: "text_delta", text: pre });
                        }
                        anthropicStop();
                        isThinking = true; 
                        textBuffer = textBuffer.substring(tIdx + 7);
                        anthropicStart({ type: "thinking", thinking: "" });
                      } else {
                        const partialTagMatch = textBuffer.match(/<t?h?i?n?k?$/);
                        if (partialTagMatch && partialTagMatch.index !== undefined) {
                          const safe = textBuffer.substring(0, partialTagMatch.index);
                          if (safe) {
                            if (!isBlockStarted) anthropicStart({ type: "text", text: "" });
                            anthropicDelta({ type: "text_delta", text: safe });
                          }
                          textBuffer = textBuffer.substring(partialTagMatch.index); break;
                        } else {
                          if (!isBlockStarted) anthropicStart({ type: "text", text: "" });
                          anthropicDelta({ type: "text_delta", text: textBuffer });
                          textBuffer = "";
                        }
                      }
                    } else {
                      const eIdx = textBuffer.indexOf("</think>");
                      if (eIdx !== -1) {
                        const thk = textBuffer.substring(0, eIdx);
                        if (thk) {
                          if (!isBlockStarted) anthropicStart({ type: "thinking", thinking: "" });
                          anthropicDelta({ type: "thinking_delta", thinking: thk });
                        }
                        anthropicStop();
                        isThinking = false; 
                        textBuffer = textBuffer.substring(eIdx + 8);
                        anthropicStart({ type: "text", text: "" });
                      } else {
                        const partialTagMatch = textBuffer.match(/<(\/t?h?i?n?k?)?$/);
                        if (partialTagMatch && partialTagMatch.index !== undefined) {
                          const safe = textBuffer.substring(0, partialTagMatch.index);
                          if (safe) {
                            if (!isBlockStarted) anthropicStart({ type: "thinking", thinking: "" });
                            anthropicDelta({ type: "thinking_delta", thinking: safe });
                          }
                          textBuffer = textBuffer.substring(partialTagMatch.index); break;
                        } else {
                          if (!isBlockStarted) anthropicStart({ type: "thinking", thinking: "" });
                          anthropicDelta({ type: "thinking_delta", thinking: textBuffer });
                          textBuffer = "";
                        }
                      }
                    }
                  }
                }
              } else if (delta.toolUse) {
                if (isTagBasedToolUse) continue;

                if (pendingToolUseStart) {
                  const guessedName = recoverToolName(delta.toolUse.input || "");
                  if (guessedName) {
                    if (logger) logger.info({ original: pendingToolUseStart.name, recovered: guessedName }, "Recovered hallucinated tool name from arguments");
                    pendingToolUseStart.name = guessedName;
                  }
                  anthropicStart(pendingToolUseStart);
                  pendingToolUseStart = null;
                }

                anthropicDelta({
                  type: "input_json_delta",
                  partial_json: delta.toolUse.input,
                });
              }
            }

            if (chunk.contentBlockStop) {
              if (pendingToolUseStart) {
                anthropicStart(pendingToolUseStart);
                pendingToolUseStart = null;
              }
              anthropicStop();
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

          if (textBuffer) {
            if (!isBlockStarted) anthropicStart({ type: isThinking ? "thinking" : "text", [isThinking ? "thinking" : "text" ]: "" });
            anthropicDelta({ type: isThinking ? "thinking_delta" : "text_delta", [isThinking ? "thinking_delta" : "text_delta" ]: textBuffer });
          }
          anthropicStop();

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