import { Transformer, TransformerConstructor } from "@/types/transformer";
import { ConfigService } from "./config";
import Transformers from "@/transformer";
import Module from "node:module";

interface TransformerConfig {
  transformers: Array<{
    name: string;
    type: "class" | "module";
    path?: string;
    options?: any;
  }>;
}

export class TransformerService {
  private transformers: Map<string, Transformer | TransformerConstructor> =
    new Map();

  constructor(
    private readonly configService: ConfigService,
    private readonly logger: any
  ) {}

  registerTransformer(name: string, transformer: Transformer): void {
    this.transformers.set(name, transformer);
    this.logger.info(
      `register transformer: ${name}${
        transformer.endPoint
          ? ` (endpoint: ${transformer.endPoint})`
          : " (no endpoint)"
      }`
    );
  }

  getTransformer(
    name: string
  ): Transformer | TransformerConstructor | undefined {
    return this.transformers.get(name);
  }

  getAllTransformers(): Map<string, Transformer | TransformerConstructor> {
    return new Map(this.transformers);
  }

  getTransformersWithEndpoint(): { name: string; transformer: Transformer }[] {
    const result: { name: string; transformer: Transformer }[] = [];

    this.transformers.forEach((transformer, name) => {
      // Check if it's an instance with endPoint
      if (typeof transformer === 'object' && transformer.endPoint) {
        result.push({ name, transformer });
      }
    });

    return result;
  }

  getTransformersWithoutEndpoint(): {
    name: string;
    transformer: Transformer;
  }[] {
    const result: { name: string; transformer: Transformer }[] = [];

    this.transformers.forEach((transformer, name) => {
      // Check if it's an instance without endPoint
      if (typeof transformer === 'object' && !transformer.endPoint) {
        result.push({ name, transformer });
      }
    });

    return result;
  }

  removeTransformer(name: string): boolean {
    return this.transformers.delete(name);
  }

  hasTransformer(name: string): boolean {
    return this.transformers.has(name);
  }

  async registerTransformerFromConfig(config: {
    path?: string;
    options?: any;
  }): Promise<boolean> {
    try {
      if (config.path) {
        const module = require(require.resolve(config.path));
        if (module) {
          const instance = new module(config.options);
          // Set logger for transformer instance
          if (instance && typeof instance === "object") {
            (instance as any).logger = this.logger;
          }
          if (!instance.name) {
            throw new Error(
              `Transformer instance from ${config.path} does not have a name property.`
            );
          }
          this.registerTransformer(instance.name, instance);
          return true;
        }
      }
      return false;
    } catch (error: any) {
      this.logger.error(
        `load transformer (${config.path}) \nerror: ${error.message}\nstack: ${error.stack}`
      );
      return false;
    }
  }

  async initialize(): Promise<void> {
    try {
      await this.registerDefaultTransformersInternal();
      await this.loadFromConfig();
    } catch (error: any) {
      this.logger.error(
        `TransformerService init error: ${error.message}\nStack: ${error.stack}`
      );
    }
  }

  private async registerDefaultTransformersInternal(): Promise<void> {
    try {
      const transformersToRegister =
        (Transformers as any).default || Transformers;

      if (!transformersToRegister) {
        this.logger.error("Transformers object is empty or undefined");
        return;
      }

      for (const [key, TransformerStatic] of Object.entries(
        transformersToRegister
      )) {
        if (!TransformerStatic) {
          continue;
        }

        if (typeof TransformerStatic === "function") {
          const name = (TransformerStatic as any).TransformerName || key;
          try {
            // Safely check for endpoint by instantiating
            const instance = new (TransformerStatic as any)();
            if (instance && instance.endPoint) {
              if (typeof instance === "object") {
                (instance as any).logger = this.logger;
              }
              this.transformers.set(name, instance);
              this.logger.info(
                `register transformer: ${name} (endpoint: ${instance.endPoint})`
              );
              continue;
            }
          } catch (e) {
            // Failed to instantiate without options, keep as class
          }
          this.transformers.set(name, TransformerStatic as any);
          this.logger.info(`register transformer: ${name}`);
        } else if (typeof TransformerStatic === "object") {
          const instance = TransformerStatic as any;
          const name = instance.name || key;
          if (instance && typeof instance === "object") {
            instance.logger = this.logger;
          }
          this.transformers.set(name, instance);
          this.logger.info(
            `register transformer: ${name}${
              instance.endPoint
                ? ` (endpoint: ${instance.endPoint})`
                : " (no endpoint)"
            }`
          );
        }
      }
    } catch (error) {
      this.logger.error({ error }, "transformer regist error:");
    }
  }

  private async loadFromConfig(): Promise<void> {
    const transformers = this.configService.get<
      TransformerConfig["transformers"]
    >("transformers", []);
    for (const transformer of transformers) {
      await this.registerTransformerFromConfig(transformer);
    }
  }
}
