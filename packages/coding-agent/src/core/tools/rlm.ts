/**
 * RLM Tools for Pi Coding Agent
 *
 * Adapts RLM (Recursive Language Models) from pi-ai to AgentTool format
 * for integration with the coding agent's tool system.
 */

import type { AgentTool, AgentToolResult } from "@mariozechner/pi-agent-core";
import type { Api, Model } from "@mariozechner/pi-ai";
import { Type } from "@sinclair/typebox";
import { createRLMIntegration, RLM_SYSTEM_PROMPT_ADDITION, type RLMIntegration } from "./rlm-integration.js";

export { RLM_SYSTEM_PROMPT_ADDITION };

export interface RLMToolDetails {
	tokensStored?: number;
	contextId?: string;
	subQueries?: number;
	depth?: number;
}

export interface RLMToolsOptions {
	/** Function to get the current model for RLM sub-queries */
	getModel: () => Model<Api>;
	/** Whether to log RLM activity */
	verbose?: boolean;
	/** Custom logger */
	log?: (message: string) => void;
}

// Tool parameter schemas
const rlmStoreSchema = Type.Object({
	content: Type.String({ description: "The content to store" }),
	source: Type.Optional(Type.String({ description: "Source identifier (e.g., file path, URL)" })),
});

const rlmStoreFileSchema = Type.Object({
	path: Type.String({ description: "Path to the file to store" }),
});

const rlmQuerySchema = Type.Object({
	query: Type.String({ description: "The question to answer about the stored contexts" }),
	contextIds: Type.Optional(
		Type.Array(Type.String(), { description: "Optional: limit query to specific context IDs" }),
	),
});

const rlmListSchema = Type.Object({});

const rlmClearSchema = Type.Object({
	contextId: Type.Optional(Type.String({ description: "Optional: clear only this specific context" })),
});

export type RLMToolName = "rlm_store" | "rlm_store_file" | "rlm_query" | "rlm_list" | "rlm_clear";

export const RLM_TOOL_NAMES: RLMToolName[] = ["rlm_store", "rlm_store_file", "rlm_query", "rlm_list", "rlm_clear"];

/**
 * Create RLM AgentTools for the coding agent
 */
export function createRLMAgentTools(options: RLMToolsOptions): {
	tools: Record<RLMToolName, AgentTool>;
	integration: RLMIntegration;
} {
	const integration = createRLMIntegration(options);

	const createExecute =
		(name: string) =>
		async (_toolCallId: string, params: unknown, signal?: AbortSignal): Promise<AgentToolResult<RLMToolDetails>> => {
			if (signal?.aborted) {
				return {
					content: [{ type: "text", text: "Operation aborted" }],
					details: {},
				};
			}

			try {
				const result = await integration.handleToolCall(name, params as Record<string, unknown>);
				return {
					content: [{ type: "text", text: result }],
					details: {},
				};
			} catch (error) {
				const message = error instanceof Error ? error.message : "Unknown error";
				return {
					content: [{ type: "text", text: `Error: ${message}` }],
					details: {},
				};
			}
		};

	const tools: Record<RLMToolName, AgentTool> = {
		rlm_store: {
			name: "rlm_store",
			label: "RLM Store",
			description: `Store large content in RLM memory for efficient querying. Use this when you need to analyze content that might be too large for the context window. Returns a context ID for use with rlm_query.`,
			parameters: rlmStoreSchema,
			execute: createExecute("rlm_store"),
		},
		rlm_store_file: {
			name: "rlm_store_file",
			label: "RLM Store File",
			description: `Store a file's content in RLM memory. Reads the file and stores it for efficient querying. Use for large files that might exceed context limits.`,
			parameters: rlmStoreFileSchema,
			execute: createExecute("rlm_store_file"),
		},
		rlm_query: {
			name: "rlm_query",
			label: "RLM Query",
			description: `Query stored contexts using recursive decomposition. The query is answered by recursively analyzing portions of stored contexts without loading everything at once. Ideal for questions spanning large codebases or documents.`,
			parameters: rlmQuerySchema,
			execute: createExecute("rlm_query"),
		},
		rlm_list: {
			name: "rlm_list",
			label: "RLM List",
			description: "List all contexts currently stored in RLM memory with their IDs and sizes",
			parameters: rlmListSchema,
			execute: createExecute("rlm_list"),
		},
		rlm_clear: {
			name: "rlm_clear",
			label: "RLM Clear",
			description: "Clear stored RLM contexts. Optionally specify a contextId to clear only that context.",
			parameters: rlmClearSchema,
			execute: createExecute("rlm_clear"),
		},
	};

	return { tools, integration };
}

/**
 * Check if a tool name is an RLM tool
 */
export function isRLMTool(name: string): name is RLMToolName {
	return RLM_TOOL_NAMES.includes(name as RLMToolName);
}
