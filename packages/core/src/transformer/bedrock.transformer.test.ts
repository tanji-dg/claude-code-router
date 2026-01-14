import { describe, it, expect, vi, beforeEach } from 'vitest';
import { BedrockTransformer } from './bedrock.transformer';
import { UnifiedChatRequest } from '../types/llm';

// Mock AWS SDK
const mockSend = vi.fn();
vi.mock('@aws-sdk/client-bedrock-runtime', () => {
  return {
    BedrockRuntimeClient: vi.fn().mockImplementation(function() {
      return { send: mockSend };
    }),
    ConverseCommand: vi.fn(),
    ConverseStreamCommand: vi.fn(),
  };
});

vi.mock('@aws-sdk/credential-providers', () => ({
  fromNodeProviderChain: vi.fn().mockReturnValue(() => Promise.resolve({
    accessKeyId: 'test-key',
    secretAccessKey: 'test-secret',
  })),
}));

describe('BedrockTransformer', () => {
  let transformer: BedrockTransformer;

  beforeEach(() => {
    vi.clearAllMocks();
    transformer = new BedrockTransformer({ region: 'us-east-1' });
  });

  it('should transform basic request to Bedrock format', async () => {
    const request: UnifiedChatRequest = {
      model: 'anthropic.claude-3-sonnet',
      messages: [
        { role: 'user', content: 'Hello' }
      ],
      max_tokens: 100,
      temperature: 0.7,
      stream: false
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };
    
    // Simulate non-stream response
    mockSend.mockResolvedValueOnce({
      output: {
        message: {
          content: [{ text: 'Hi there!' }]
        }
      },
      stopReason: 'end_turn',
      usage: { inputTokens: 10, outputTokens: 5 }
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    
    expect(result.isCustomResponse).toBe(true);
    const response = await (result.response as Response).json();
    expect(response.content[0].text).toBe('Hi there!');
    expect(response.usage.input_tokens).toBe(10);
  });

  it('should handle tool calls in request', async () => {
    const request: UnifiedChatRequest = {
      model: 'anthropic.claude-3-sonnet',
      messages: [
        { role: 'user', content: 'Use tool' }
      ],
      tools: [
        {
          type: 'function',
          function: {
            name: 'get_weather',
            description: 'Get weather',
            parameters: { type: 'object', properties: { location: { type: 'string' } } }
          }
        }
      ],
      stream: false
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };
    
    mockSend.mockResolvedValueOnce({
      output: {
        message: {
          content: [{
            toolUse: {
              toolUseId: 'tc_1',
              name: 'get_weather',
              input: { location: 'Tokyo' }
            }
          }]
        }
      },
      stopReason: 'tool_use'
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    const response = await (result.response as Response).json();
    
    expect(response.content[0].type).toBe('tool_use');
    expect(response.content[0].name).toBe('get_weather');
    expect(response.content[0].input.location).toBe('Tokyo');
  });

  it('should handle streaming response', async () => {
    const request: UnifiedChatRequest = {
      model: 'anthropic.claude-3-sonnet',
      messages: [{ role: 'user', content: 'Stream this' }],
      stream: true
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };

    // Mock stream
    const mockBedrockStream = (async function* () {
      yield { contentBlockStart: { start: { text: "" }, index: 0 } };
      yield { contentBlockDelta: { delta: { text: "Hello" }, index: 0 } };
      yield { contentBlockDelta: { delta: { text: " world" }, index: 0 } };
      yield { messageStop: { stopReason: "end_turn" } };
      yield { metadata: { usage: { inputTokens: 5, outputTokens: 2 } } };
    })();

    mockSend.mockResolvedValueOnce({
      stream: mockBedrockStream
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    expect(result.isCustomResponse).toBe(true);
    
    const response = result.response as Response;
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    
    let events = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      events += decoder.decode(value);
    }

    expect(events).toContain('message_start');
    expect(events).toContain('Hello');
    expect(events).toContain('world');
    expect(response.body).toBeInstanceOf(ReadableStream);
  });

  it('should parse <think> tags in non-streaming response', async () => {
    const request: UnifiedChatRequest = {
      model: 'deepseek.v3-v1:0',
      messages: [{ role: 'user', content: 'Think about this' }],
      stream: false
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };
    
    mockSend.mockResolvedValueOnce({
      output: {
        message: {
          content: [{ text: 'Here is my thought: <think>I am thinking</think> Done.' }]
        }
      },
      stopReason: 'end_turn',
      usage: { inputTokens: 10, outputTokens: 5 }
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    const response = await (result.response as Response).json();
    
    expect(response.content).toHaveLength(3);
    expect(response.content[0]).toEqual({ type: 'text', text: 'Here is my thought: ' });
    expect(response.content[1]).toEqual({ type: 'thinking', thinking: 'I am thinking' });
    expect(response.content[2]).toEqual({ type: 'text', text: ' Done.' });
  });

  it('should parse <think> tags in streaming response across chunks', async () => {
    const request: UnifiedChatRequest = {
      model: 'deepseek.v3-v1:0',
      messages: [{ role: 'user', content: 'Stream thinking' }],
      stream: true
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };

    // Mock stream with split <think> tags
    const mockBedrockStream = (async function* () {
      yield { contentBlockStart: { start: { text: "" }, index: 0 } };
      yield { contentBlockDelta: { delta: { text: "Thought: <th" }, index: 0 } };
      yield { contentBlockDelta: { delta: { text: "ink>Thinking...<" }, index: 0 } };
      yield { contentBlockDelta: { delta: { text: "/think> Result" }, index: 0 } };
      yield { messageStop: { stopReason: "end_turn" } };
    })();

    mockSend.mockResolvedValueOnce({
      stream: mockBedrockStream
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    const response = result.response as Response;
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    
    let events = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      events += decoder.decode(value);
    }

    // Sequential indexing check
    expect(events).toContain('"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Thought: "}');
    expect(events).toContain('"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"Thinking..."}');
    expect(events).toContain('"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":" Result"}');
  });

  it('should handle native reasoningContent from Bedrock', async () => {
    const request: UnifiedChatRequest = {
      model: 'anthropic.claude-3-7-sonnet-20250219-v1:0',
      messages: [{ role: 'user', content: 'Native thinking' }],
      stream: true
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };

    // Mock stream with native reasoningContent
    const mockBedrockStream = (async function* () {
      yield { contentBlockStart: { start: { reasoningContent: { reasoningText: { text: "" } } }, index: 0 } };
      yield { contentBlockDelta: { delta: { reasoningContent: { text: "I am thinking natively" } }, index: 0 } };
      yield { contentBlockStop: { index: 0 } };
      yield { contentBlockStart: { start: { text: "" }, index: 1 } };
      yield { contentBlockDelta: { delta: { text: "Here is the answer" }, index: 1 } };
      yield { messageStop: { stopReason: "end_turn" } };
    })();

    mockSend.mockResolvedValueOnce({
      stream: mockBedrockStream
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    const response = result.response as Response;
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    
    let events = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      events += decoder.decode(value);
    }

    expect(events).toContain('"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}');
    expect(events).toContain('"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"I am thinking natively"}');
    expect(events).toContain('"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}');
    expect(events).toContain('"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Here is the answer"}');
  });

  it('should parse Kimi k2 special tags and reasoning in streaming response', async () => {
    const request: UnifiedChatRequest = {
      model: 'moonshot.kimi-k2-thinking',
      messages: [{ role: 'user', content: 'Use Kimi tool' }],
      stream: true
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };

    // Mock stream with Kimi tags and leading reasoning
    const mockBedrockStream = (async function* () {
      yield { contentBlockStart: { start: { text: "" }, index: 0 } };
      yield {
        contentBlockDelta: {
          delta: {
            text: "Thought process... <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"location\": \"Beijing\"}<|tool_call_end|><|tool_calls_section_end|>"
          },
          index: 0
        }
      };
      yield { messageStop: { stopReason: "end_turn" } };
    })();

    mockSend.mockResolvedValueOnce({
      stream: mockBedrockStream
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    const response = result.response as Response;
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    
    let events = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      events += decoder.decode(value);
    }

    // Should yield leading reasoning as thinking_delta at index 0
    expect(events).toContain('"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Thought process... "}');
    
    // Should yield tool_use content block at index 1
    expect(events).toContain('"type":"content_block_start","index":1,"content_block":{"type":"tool_use",');
    expect(events).toContain('"name":"get_weather"');
    expect(events).toMatch(/"partial_json":\s*".*Beijing.*"/);
  });

  it('should parse multiple sequential tool calls in Kimi k2 thinking response', async () => {
    const request: UnifiedChatRequest = {
      model: 'moonshot.kimi-k2-thinking',
      messages: [{ role: 'user', content: 'Do multiple things' }],
      stream: true
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };

    // Mock stream with multiple tool calls in a single chunk
    const mockBedrockStream = (async function* () {
      yield { contentBlockStart: { start: { text: "" }, index: 0 } };
      yield {
        contentBlockDelta: {
          delta: {
            text: "<|tool_calls_section_begin|><|tool_call_begin|>functions.TodoWrite:0<|tool_call_argument_begin|>{\"todos\":[]}<|tool_call_end|><|tool_call_begin|>functions.Bash:0<|tool_call_argument_begin|>{\"command\":\"ls\"}<|tool_call_end|><|tool_calls_section_end|>Result text"
          },
          index: 0
        }
      };
      yield { messageStop: { stopReason: "end_turn" } };
    })();

    mockSend.mockResolvedValueOnce({
      stream: mockBedrockStream
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    const response = result.response as Response;
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    
    let events = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      events += decoder.decode(value);
    }

    // Index 0: thinking (empty start)
    // Index 1: TodoWrite
    expect(events).toContain('"index":1,"content_block":{"type":"tool_use"');
    expect(events).toContain('"name":"TodoWrite"');
    expect(events).toMatch(/"partial_json":\s*".*todos.*"/);
    
    // Index 2: Bash
    expect(events).toContain('"index":2,"content_block":{"type":"tool_use"');
    expect(events).toContain('"name":"Bash"');
    expect(events).toMatch(/"partial_json":\s*".*ls.*"/);

    // Index 3: text (Result text)
    expect(events).toContain('"index":3,"delta":{"type":"text_delta","text":"Result text"}');
  });

  it('should parse Kimi tags in reasoningContent and ensure sequential indexing', async () => {
    const request: UnifiedChatRequest = {
      model: 'moonshot.kimi-k2-thinking',
      messages: [{ role: 'user', content: 'Turn 2' }],
      stream: true
    };

    const provider = { name: 'bedrock', baseUrl: '', apiKey: 'any', models: [] };

    // Mock stream where tags appear in reasoningContent (common in Turn 2)
    const mockBedrockStream = (async function* () {
      yield { contentBlockStart: { start: { text: "" }, index: 0 } };
      yield { contentBlockDelta: { delta: { text: "Thought... " }, index: 0 } };
      yield { contentBlockStop: { index: 0 } };
      // Turn 2 Bedrock often sends next blocks
      yield { contentBlockStart: { start: { reasoningContent: { reasoningText: { text: "" } } }, index: 1 } };
      yield {
        contentBlockDelta: {
          delta: {
            reasoningContent: {
              text: '<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location":"London"}<|tool_call_end|><|tool_calls_section_end|>' 
            }
          },
          index: 1
        }
      };
      yield { messageStop: { stopReason: "end_turn" } };
    })();

    mockSend.mockResolvedValueOnce({
      stream: mockBedrockStream
    });

    const result = await transformer.transformRequestIn(request, provider, {});
    const response = result.response as Response;
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    
    let events = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      events += decoder.decode(value);
    }

    // Verify index 0 is thinking (from leading text)
    expect(events).toContain('"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}');
    expect(events).toContain('"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Thought... "}');
    
    // Verify index 1 is thinking block start for reasoningContent
    expect(events).toContain('"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":""}');

    // Verify index 2 is tool_use (parsed from reasoningContent)
    expect(events).toContain('"type":"content_block_start","index":2,"content_block":{"type":"tool_use"');
    expect(events).toContain('"name":"get_weather"');
    expect(events).toMatch(/"index":2,"delta":{"type":"input_json_delta","partial_json":\s*".*London.*"}/);
    
    // Ensure unique sequential indices
    const eventObjects = events.split('\n\n').filter(Boolean).map(e => {
      try {
        const parts = e.split('data: ');
        if (parts.length < 2) return {};
        return JSON.parse(parts[1]);
      } catch (err) {
        return {};
      }
    });
    const indices = eventObjects.filter(o => o.index !== undefined).map(o => o.index);
    const uniqueIndices = Array.from(new Set(indices)).sort((a, b) => Number(a) - Number(b));
    expect(uniqueIndices).toEqual([0, 1, 2]);
  });

  it('should detect and block loops', async () => {
    const request: any = {
      model: 'anthropic.claude-3-5-sonnet-20240620-v1:0',
      messages: [{ role: 'user', content: 'Hello' }],
    };

    const provider: any = { name: 'bedrock', baseUrl: 'http://localhost:8000', apiKey: 'any', models: [] };
    const context: any = {};

    // Mock Bedrock client to throw ValidationException
    mockSend.mockRejectedValue({
      name: 'ValidationException',
      message: 'Invalid request'
    });

    // First attempt
    await expect(transformer.transformRequestIn(request, provider, context)).rejects.toMatchObject({
      name: 'ValidationException'
    });

    // Second attempt
    await expect(transformer.transformRequestIn(request, provider, context)).rejects.toMatchObject({
      name: 'ValidationException'
    });

    // Third attempt (should still be ValidationException because consecutiveErrorCount is now 2)
    await expect(transformer.transformRequestIn(request, provider, context)).rejects.toMatchObject({
      name: 'ValidationException'
    });

    // Fourth attempt (consecutiveErrorCount > 2)
    await expect(transformer.transformRequestIn(request, provider, context)).rejects.toThrow('Loop detected');
  });
});
