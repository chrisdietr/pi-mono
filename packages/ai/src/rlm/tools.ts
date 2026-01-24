/**
 * RLM Tools for Agent Integration
 *
 * Provides tool definitions that can be added to any pi agent
 * to enable RLM capabilities for processing large contexts.
 */

import { Type } from "@sinclair/typebox";
import type { Api, Model, Tool } from "../index.js";
import { createRLMContext, type RLMContext } from "./context.js";
import { type RLMQueryOptions, rlmQuery } from "./query.js";

export interface RLMTools {
	/** The tools to add to the agent */
	tools: Tool[];

	/** Handle a tool call, returns the result string */
	handleToolCall(name: string, args: Record<string, unknown>): Promise<string>;

	/** Get the underlying context store */
	getContext(): RLMContext;

	/** Reset the RLM state */
	reset(): void;
}

export interface CreateRLMToolsOptions {
	/** Model to use for RLM sub-queries */
	getModel: () => Model<Api>;

	/** Abort signal */
	signal?: AbortSignal;

	/** Callback when RLM executes a sub-query */
	onSubQuery?: (depth: number, query: string, contextId: string) => void;

	/** Callback when content is stored */
	onStore?: (id: string, tokenEstimate: number, source?: string) => void;
}

/**
 * Create RLM tools for agent integration
 */
export function createRLMTools(options: CreateRLMToolsOptions): RLMTools {
	const context = createRLMContext();
	const { getModel, signal, onSubQuery, onStore } = options;

	const tools: Tool[] = [
		{
			name: "rlm_store",
			description: `Store large content (files, API responses, etc.) in RLM memory for efficient querying.
Use this when you need to analyze content that might be too large for the context window.
Returns a context ID that can be used with rlm_query.`,
			parameters: Type.Object({
				content: Type.String({ description: "The content to store" }),
				source: Type.Optional(Type.String({ description: "Source identifier (e.g., file path, URL)" })),
			}),
		},
		{
			name: "rlm_store_file",
			description: `Store a file's content in RLM memory. Reads the file and stores it for efficient querying.
Use for large files that might exceed context limits.`,
			parameters: Type.Object({
				path: Type.String({ description: "Path to the file to store" }),
			}),
		},
		{
			name: "rlm_query",
			description: `Query stored contexts using recursive decomposition. The query will be answered by
recursively analyzing relevant portions of stored contexts without loading everything at once.
This is ideal for questions that span large codebases or documents.`,
			parameters: Type.Object({
				query: Type.String({ description: "The question to answer about the stored contexts" }),
				contextIds: Type.Optional(
					Type.Array(Type.String(), { description: "Optional: limit query to specific context IDs" }),
				),
			}),
		},
		{
			name: "rlm_list",
			description: "List all contexts currently stored in RLM memory",
			parameters: Type.Object({}),
		},
		{
			name: "rlm_clear",
			description: "Clear all stored RLM contexts",
			parameters: Type.Object({
				contextId: Type.Optional(Type.String({ description: "Optional: clear only this specific context" })),
			}),
		},
	];

	async function handleToolCall(name: string, args: Record<string, unknown>): Promise<string> {
		switch (name) {
			case "rlm_store": {
				const { content, source } = args as { content: string; source?: string };
				const id = context.store(content, { source });
				const tokens = context.tokenCount(id) ?? 0;
				onStore?.(id, tokens, source);
				return `Stored ${tokens} tokens as "${id}"${source ? ` (source: ${source})` : ""}`;
			}

			case "rlm_store_file": {
				const { path } = args as { path: string };
				// Note: File reading should be done by the agent's existing file tools
				// This tool expects the content to be passed, or we can integrate with fs
				try {
					const fs = await import("fs/promises");
					const content = await fs.readFile(path, "utf-8");
					const id = context.store(content, { source: path });
					const tokens = context.tokenCount(id) ?? 0;
					onStore?.(id, tokens, path);
					return `Stored file "${path}" (${tokens} tokens) as "${id}"`;
				} catch (e) {
					return `Failed to read file: ${e instanceof Error ? e.message : "unknown error"}`;
				}
			}

			case "rlm_query": {
				const { query } = args as { query: string; contextIds?: string[] };

				const queryOptions: RLMQueryOptions = {
					model: getModel(),
					context,
					signal,
					onSubQuery,
				};

				try {
					const result = await rlmQuery(query, queryOptions);
					return `${result.answer}\n\n---\n[RLM: ${result.subQueries} sub-queries, depth ${result.depth}, ${result.totalTokensUsed} tokens]`;
				} catch (e) {
					if (e instanceof Error && e.message === "RLM query aborted") {
						return "[RLM query was cancelled]";
					}
					return `RLM query failed: ${e instanceof Error ? e.message : "unknown error"}`;
				}
			}

			case "rlm_list": {
				const contexts = context.list();
				if (contexts.length === 0) {
					return "No contexts stored in RLM memory";
				}
				return contexts
					.map((c) => `- ${c.id}: ${c.metadata.source ?? "unknown"} (~${c.metadata.tokenEstimate} tokens)`)
					.join("\n");
			}

			case "rlm_clear": {
				const { contextId } = args as { contextId?: string };
				if (contextId) {
					const removed = context.remove(contextId);
					return removed ? `Removed context "${contextId}"` : `Context "${contextId}" not found`;
				} else {
					context.clear();
					return "Cleared all RLM contexts";
				}
			}

			default:
				return `Unknown RLM tool: ${name}`;
		}
	}

	return {
		tools,
		handleToolCall,
		getContext: () => context,
		reset: () => context.clear(),
	};
}
