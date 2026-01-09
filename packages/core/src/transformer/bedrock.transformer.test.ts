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

