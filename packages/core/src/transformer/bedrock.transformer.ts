import {
  BedrockRuntimeClient,
  ConverseCommand,
  ConverseStreamCommand,
  Message,
  ContentBlock,
  ToolConfiguration,
} from "@aws-sdk/client-bedrock-runtime";
import { fromNodeProviderChain } from "@aws-sdk/credential-providers";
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
    // Loop detection: Hash the messages to see if we are repeating the same failing request
    const currentHash = Buffer.from(JSON.stringify(request.messages)).toString("base64").substring(0, 100);
    if (this.lastRequestHash === currentHash && this.consecutiveErrorCount > 2) {
      this.logger?.error({ hash: currentHash }, "Loop detected: Same request failing multiple times.");
      throw new Error("Loop detected: The model is stuck in a retry loop with validation errors. Please check your prompt or tool usage.");
    }

    const credentials = await this.getCredentials();
    const client = new BedrockRuntimeClient({
      region: this.region,
      credentials,
      endpoint: provider.baseUrl && provider.baseUrl.startsWith("http") ? provider.baseUrl : undefined,
    });

    try {
      const input = this.convertToBedrockInput(request);
      
      if (request.stream) {
        const command = new ConverseStreamCommand(input);
        const response = await client.send(command);
        
        if (!response.stream) {
          throw new Error("No stream received from Bedrock");
        }

        // Reset error count on successful SDK call (send)
        this.lastRequestHash = currentHash;
        this.consecutiveErrorCount = 0;

        const anthropicStream = this.convertBedrockStreamToAnthropic(response.stream, request.model);
        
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

        const anthropicResponse = this.convertBedrockResponseToAnthropic(response, request.model);
        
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
      return await fromNodeProviderChain({
        profile: this.profile,
      })();
    } catch (error) {
      this.logger?.error("Failed to get AWS credentials", error);
      throw new Error("AWS credentials not found. Please configure AWS CLI or environment variables.");
    }
  }

  private convertToBedrockInput(request: UnifiedChatRequest): any {
    const systemText = this.extractSystemText(request);
    const anthropicMessages = request.messages.filter(m => m.role !== "system");
    
    // 1. Convert all messages to Bedrock blocks first, keeping original order
    const rawBedrockMessages = anthropicMessages.map(m => ({
      role: (m.role === "assistant") ? "assistant" : "user",
      content: this.convertAnthropicContentToBedrock(m),
      originalRole: m.role
    }));

    // 2. Reconstruct messages to satisfy Bedrock Converse API constraints:
    // - Roles must alternate: user, assistant, user, assistant...
    // - Every tool_use in an assistant message MUST have a corresponding tool_result in the IMMEDIATELY following user message.
    
    const finalMessages: Message[] = [];
    let i = 0;

    while (i < rawBedrockMessages.length) {
      let currentMsg = rawBedrockMessages[i];
      let role = currentMsg.role as "user" | "assistant";
      let content: ContentBlock[] = [...currentMsg.content];

      // Merge contiguous messages of the same role
      let j = i + 1;
      while (j < rawBedrockMessages.length && rawBedrockMessages[j].role === role) {
        content.push(...rawBedrockMessages[j].content);
        j++;
      }
      i = j;

      // If this is an assistant message with tool_use, the NEXT message MUST be a user message with tool_results
      if (role === "assistant" && content.some(b => b.toolUse)) {
        const toolUseIds = content.filter(b => b.toolUse).map(b => b.toolUse!.toolUseId!);
        
        // Look ahead for tool_results corresponding to these IDs
        const toolResults: ContentBlock[] = [];
        let nextUserContent: ContentBlock[] = [];
        
        // Scan remaining messages to find tool results
        let k = i;
        const usedIndices = new Set<number>();
        while (k < rawBedrockMessages.length) {
          const lookaheadMsg = rawBedrockMessages[k];
          
          const results = lookaheadMsg.content.filter(b => b.toolResult && toolUseIds.includes(b.toolResult.toolUseId!));
          if (results.length > 0) {
            toolResults.push(...results);
            usedIndices.add(k);
          }
          
          // If we encounter another assistant message, we stop looking
          if (lookaheadMsg.role === "assistant") break;
          
          // If we found a user message that isn't just tool results, keep its content
          if (lookaheadMsg.role === "user") {
            const nonResultContent = lookaheadMsg.content.filter(b => !b.toolResult);
            nextUserContent.push(...nonResultContent);
            usedIndices.add(k);
          }
          k++;
        }

        // Push assistant message
        finalMessages.push({ role: "assistant", content });

        // Construct the mandatory following user message
        // Place tool results FIRST, as some implementations are sensitive to order
        const combinedUserContent = [...toolResults, ...nextUserContent];
        
        // Bedrock requires at least one content block.
        if (combinedUserContent.length === 0) {
          combinedUserContent.push({ text: "I have processed the request." });
        }

        finalMessages.push({ role: "user", content: combinedUserContent });
        
        // Skip the indices we've already consumed/merged
        // We only skip contiguous consumed messages to keep the while loop simple
        while (usedIndices.has(i)) {
          i++;
        }
      } else {
        // Normal role handling (merge or append)
        if (finalMessages.length > 0 && finalMessages[finalMessages.length - 1].role === role) {
          finalMessages[finalMessages.length - 1].content!.push(...content);
        } else {
          finalMessages.push({ role, content });
        }
      }
    }

    // Bedrock Constraint Fix 3: Must start with 'user'.
    if (finalMessages.length > 0 && finalMessages[0].role === "assistant") {
      finalMessages.unshift({ role: "user", content: [{ text: "Hello" }] });
    }

    // Ensure alternating roles and valid content
    const alternatingMessages: Message[] = [];
    finalMessages.forEach((m, idx) => {
      // Filter out invalid blocks (empty text, etc)
      const validContent = m.content?.filter(b => {
        if (b.text !== undefined) return b.text.trim().length > 0;
        return true;
      });

      if (!validContent || validContent.length === 0) {
        if (this.logger) this.logger.trace({ index: idx, role: m.role }, "Filtering out empty message/content block");
        return;
      }

      if (alternatingMessages.length > 0 && alternatingMessages[alternatingMessages.length - 1].role === m.role) {
        if (this.logger) this.logger.trace({ index: idx, role: m.role }, "Merging contiguous role content");
        alternatingMessages[alternatingMessages.length - 1].content!.push(...validContent);
      } else {
        alternatingMessages.push({ role: m.role as any, content: validContent });
      }
    });

    if (this.logger) {
      this.logger.trace({ 
        originalCount: request.messages.length,
        finalCount: alternatingMessages.length,
        messages: alternatingMessages.map((m, i) => ({
          index: i,
          role: m.role,
          contentTypes: m.content?.map(c => Object.keys(c)[0])
        }))
      }, "Final Bedrock Converse API Input Structure");
      
      // Full message dump for deep inspection
      this.logger.trace({ 
        fullMessages: JSON.stringify(alternatingMessages, (key, value) => 
          key === "bytes" ? "<binary>" : value
        )
      }, "Final Bedrock Converse API Full Payload");
    }

    const toolConfig: ToolConfiguration | undefined = request.tools ? {
      tools: request.tools.map(t => ({
        toolSpec: {
          name: t.function.name,
          description: t.function.description,
          inputSchema: {
            json: t.function.parameters
          }
        }
      })),
      toolChoice: this.mapToolChoice(request.tool_choice, request.model)
    } : undefined;

    const maxTokens = request.max_tokens && request.max_tokens > 8192 ? 8192 : request.max_tokens;

    const input: any = {
      modelId: request.model,
      messages: alternatingMessages,
      system: systemText ? [{ text: systemText }] : undefined,
      inferenceConfig: {
        maxTokens: maxTokens,
        temperature: request.temperature,
      },
      toolConfig,
    };

    // Support thinking mode for models that support it (DeepSeek V3, Claude 3.7, etc.)
    // Note: For DeepSeek V3.1, it's recommended to disable thinking mode when using tools
    // for better reliability, as per research.
    const isDeepSeek = request.model.includes("deepseek");
    const hasTools = request.tools && request.tools.length > 0;

    if (request.reasoning && request.reasoning.max_tokens) {
      if (!(isDeepSeek && hasTools)) {
        input.additionalModelRequestFields = {
          thinking: {
            type: "enabled",
            budget_tokens: request.reasoning.max_tokens,
          }
        };
      }
    }

    return input;
  }

  private mapToolChoice(toolChoice: any, modelId: string): any {
    if (!toolChoice || toolChoice === "auto") {
      return { auto: {} };
    }

    // According to research, DeepSeek on Bedrock is most stable with "auto".
    if (modelId.includes("deepseek")) {
      return { auto: {} };
    }

    if (toolChoice === "any" || toolChoice === "required") {
      return { any: {} };
    }

    if (typeof toolChoice === "object" && toolChoice.type === "function") {
      return {
        tool: {
          name: toolChoice.function.name
        }
      };
    }

    if (typeof toolChoice === "string") {
      return {
        tool: {
          name: toolChoice
        }
      };
    }

    return { auto: {} };
  }

  private extractSystemText(request: UnifiedChatRequest): string {
    let systemText = "";
    request.messages.forEach((msg) => {
      if (msg.role === "system") {
        if (typeof msg.content === "string") {
          systemText += msg.content + "\n";
        } else if (Array.isArray(msg.content)) {
          msg.content.forEach((c) => {
            if (c.type === "text") systemText += c.text + "\n";
          });
        }
      }
    });
    return systemText.trim();
  }

  private convertAnthropicContentToBedrock(msg: UnifiedMessage): ContentBlock[] {
    const blocks: ContentBlock[] = [];

    if (typeof msg.content === "string") {
      if (msg.content.trim()) {
        blocks.push({ text: msg.content });
      }
    } else if (Array.isArray(msg.content)) {
      msg.content.forEach((c: any) => {
        if (c.type === "text") {
          if (c.text?.trim()) blocks.push({ text: c.text });
        } else if (c.type === "image_url" || c.type === "image") {
          const source = c.image_url?.url || c.source?.data;
          if (source) {
            const base64Data = source.includes(",") ? source.split(",")[1] : source;
            const mediaType = c.media_type || c.source?.media_type || "image/jpeg";
            const format = mediaType.split("/")[1] || "jpeg";
            blocks.push({
              image: {
                format: format as any,
                source: { bytes: Buffer.from(base64Data, "base64") },
              },
            });
          }
        } else if (c.type === "tool_use") {
          blocks.push({
            toolUse: {
              toolUseId: c.id,
              name: c.name,
              input: c.input,
            },
          });
        } else if (c.type === "tool_result") {
          const innerContent = Array.isArray(c.content)
            ? c.content.map((item: any) => {
                if (item.type === "text") return { text: item.text };
                if (item.type === "image") {
                  const base64Data = item.source?.data;
                  const format = (item.source?.media_type || "image/jpeg").split("/")[1] || "jpeg";
                  return {
                    image: {
                      format: format as any,
                      source: { bytes: Buffer.from(base64Data, "base64") },
                    },
                  };
                }
                return { text: typeof item === "string" ? item : JSON.stringify(item) };
              })
            : [{ text: typeof c.content === "string" ? c.content : JSON.stringify(c.content) }];

          blocks.push({
            toolResult: {
              toolUseId: c.tool_use_id,
              content: innerContent,
              status: c.is_error ? "error" : "success",
            },
          });
        } else if (c.type === "thinking") {
          blocks.push({
            reasoningContent: {
              reasoningText: {
                text: c.thinking,
                signature: c.signature
              }
            } as any
          });
        }
      });
    }

    // Handle top-level tool_calls for assistant (OpenAI style)
    if (msg.role === "assistant" && msg.tool_calls) {
      msg.tool_calls.forEach((tc: any) => {
        if (!blocks.some(bc => bc.toolUse?.toolUseId === tc.id)) {
          blocks.push({
            toolUse: {
              toolUseId: tc.id,
              name: tc.function.name,
              input: typeof tc.function.arguments === "string" 
                ? JSON.parse(tc.function.arguments) 
                : tc.function.arguments,
            },
          });
        }
      });
    }

    // Handle top-level tool_call_id for tool role
    if (msg.role === "tool" && msg.tool_call_id) {
      if (!blocks.some(bc => bc.toolResult?.toolUseId === msg.tool_call_id)) {
        blocks.push({
          toolResult: {
            toolUseId: msg.tool_call_id,
            content: [{ text: typeof msg.content === "string" ? msg.content : JSON.stringify(msg.content) }],
            status: "success",
          },
        });
      }
    }

    return blocks;
  }

  private convertBedrockStreamToAnthropic(
    bedrockStream: any,
    model: string
  ): ReadableStream {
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

        // 1. Send message_start
        enqueue("message_start", {
          type: "message_start",
          message: {
            id: messageId,
            type: "message",
            role: "assistant",
            content: [],
            model: model,
            stop_reason: null,
            stop_sequence: null,
            usage: { input_tokens: 0, output_tokens: 0 },
          },
        });

        let currentContentIndex = 0;
        let totalInputTokens = 0;
        let totalOutputTokens = 0;
        let finalStopReason = "end_turn";
        let hasStartedAnyContentBlock = false;
        let fullResponseText = "";
        let isThinking = false;
        let textBuffer = "";

        try {
          for await (const chunk of bedrockStream) {
            if (logger) {
              logger.trace({ chunk }, "Bedrock raw chunk");
            }

            // 2. Handle Content Block Start
            if (chunk.contentBlockStart) {
              const start = chunk.contentBlockStart.start;
              const index = chunk.contentBlockStart.index ?? currentContentIndex;
              hasStartedAnyContentBlock = true;

              if (start.toolUse) {
                enqueue("content_block_start", {
                  type: "content_block_start",
                  index: index,
                  content_block: {
                    type: "tool_use",
                    id: start.toolUse.toolUseId,
                    name: start.toolUse.name,
                    input: {},
                  },
                });
              } else if (start.reasoningContent) {
                enqueue("content_block_start", {
                  type: "content_block_start",
                  index: index,
                  content_block: { type: "thinking", thinking: "" },
                });
              } else {
                enqueue("content_block_start", {
                  type: "content_block_start",
                  index: index,
                  content_block: { type: "text", text: "" },
                });
              }
            }

            // 3. Handle Content Block Delta
            if (chunk.contentBlockDelta) {
              const delta = chunk.contentBlockDelta.delta;
              const index = chunk.contentBlockDelta.index ?? currentContentIndex;

              // Force start a content block if a delta arrives without a start event
              if (!hasStartedAnyContentBlock) {
                if (delta.reasoningContent) {
                  enqueue("content_block_start", {
                    type: "content_block_start",
                    index: index,
                    content_block: { type: "thinking", thinking: "" },
                  });
                } else {
                  enqueue("content_block_start", {
                    type: "content_block_start",
                    index: index,
                    content_block: { type: "text", text: "" },
                  });
                }
                hasStartedAnyContentBlock = true;
              }

              // Handle reasoning content (native field in Bedrock)
              if (delta.reasoningContent?.text) {
                enqueue("content_block_delta", {
                  type: "content_block_delta",
                  index: index,
                  delta: { type: "thinking_delta", thinking: delta.reasoningContent.text },
                });
                continue;
              }

              if (delta.text) {
                fullResponseText += delta.text;
                textBuffer += delta.text;

                // Handle <think> tags for models like DeepSeek V3 that put thinking in text
                while (textBuffer.length > 0) {
                  if (!isThinking) {
                    const thinkStartIdx = textBuffer.indexOf("<think>");
                    if (thinkStartIdx !== -1) {
                      // Text before <think>
                      const beforeThink = textBuffer.substring(0, thinkStartIdx);
                      if (beforeThink) {
                        enqueue("content_block_delta", {
                          type: "content_block_delta",
                          index: index,
                          delta: { type: "text_delta", text: beforeThink },
                        });
                      }
                      isThinking = true;
                      textBuffer = textBuffer.substring(thinkStartIdx + 7);
                    } else {
                      // No <think> tag found yet, but check if we have a partial tag at the end
                      const partialTagMatch = textBuffer.match(/<t?h?i?n?k?$/);
                      if (partialTagMatch && partialTagMatch.index !== undefined) {
                        const safeText = textBuffer.substring(0, partialTagMatch.index);
                        if (safeText) {
                          enqueue("content_block_delta", {
                            type: "content_block_delta",
                            index: index,
                            delta: { type: "text_delta", text: safeText },
                          });
                        }
                        textBuffer = textBuffer.substring(partialTagMatch.index);
                        break; // Stop while loop
                      } else {
                        enqueue("content_block_delta", {
                          type: "content_block_delta",
                          index: index,
                          delta: { type: "text_delta", text: textBuffer },
                        });
                        textBuffer = "";
                      }
                    }
                  } else {
                    const thinkEndIdx = textBuffer.indexOf("</think>");
                    if (thinkEndIdx !== -1) {
                      // Thinking content until </think>
                      const thinkingContent = textBuffer.substring(0, thinkEndIdx);
                      if (thinkingContent) {
                        enqueue("content_block_delta", {
                          type: "content_block_delta",
                          index: index,
                          delta: { type: "thinking_delta", thinking: thinkingContent },
                        });
                      }
                      isThinking = false;
                      textBuffer = textBuffer.substring(thinkEndIdx + 8);
                    } else {
                      // No </think> tag found yet, but check if we have a partial tag at the end
                      // which could be the start of </think>
                      const partialTagMatch = textBuffer.match(/<(\/t?h?i?n?k?)?$/);
                      if (partialTagMatch && partialTagMatch.index !== undefined) {
                        const safeThinking = textBuffer.substring(0, partialTagMatch.index);
                        if (safeThinking) {
                          enqueue("content_block_delta", {
                            type: "content_block_delta",
                            index: index,
                            delta: { type: "thinking_delta", thinking: safeThinking },
                          });
                        }
                        textBuffer = textBuffer.substring(partialTagMatch.index);
                        break; // Stop while loop
                      } else {
                        enqueue("content_block_delta", {
                          type: "content_block_delta",
                          index: index,
                          delta: { type: "thinking_delta", thinking: textBuffer },
                        });
                        textBuffer = "";
                      }
                    }
                  }
                }
              } else if (delta.toolUse) {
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

            // 4. Handle Content Block Stop
            if (chunk.contentBlockStop) {
              enqueue("content_block_stop", {
                type: "content_block_stop",
                index: chunk.contentBlockStop.index ?? currentContentIndex,
              });
              currentContentIndex =
                (chunk.contentBlockStop.index ?? currentContentIndex) + 1;
              hasStartedAnyContentBlock = false;
            }

            // 5. Handle Message Stop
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

            // 6. Handle Metadata/Usage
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

  private convertBedrockResponseToAnthropic(response: any, model: string): any {
    const content: any[] = [];
    const bedrockContent = response.output?.message?.content || [];

    bedrockContent.forEach((block: any) => {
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
          input: block.toolUse.input,
        });
      }
    });

    return {
      id: `msg_bedrock_${uuidv4()}`,
      type: "message",
      role: "assistant",
      model: model,
      content,
      stop_reason: response.stopReason === "end_turn" ? "end_turn" : "tool_use",
      stop_sequence: null,
      usage: {
        input_tokens: response.usage?.inputTokens || 0,
        output_tokens: response.usage?.outputTokens || 0,
      },
    };
  }
}
