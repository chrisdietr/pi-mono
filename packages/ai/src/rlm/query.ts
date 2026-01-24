/**
 * RLM Query Engine
 *
 * Enables recursive LLM calls over large contexts. The root LLM can spawn
 * sub-queries over slices of stored context, building up an answer without
 * ever loading the full context into a single call.
 */

import { Type } from "@sinclair/typebox";
import { type Api, type Context, complete, type Model, type Tool } from "../index.js";
import type { RLMContext } from "./context.js";

export interface RLMQueryOptions {
	/** The model to use for queries */
	model: Model<Api>;

	/** The RLM context store */
	context: RLMContext;

	/** Maximum recursion depth (default: 5) */
	maxDepth?: number;

	/** Maximum tokens per sub-query context slice (default: 50000) */
	maxSliceTokens?: number;

	/** Abort signal for cancellation */
	signal?: AbortSignal;

	/** Callback for observing recursive calls */
	onSubQuery?: (depth: number, query: string, contextId: string) => void;
}

export interface RLMQueryResult {
	answer: string;
	subQueries: number;
	totalTokensUsed: number;
	depth: number;
}

const RLM_SYSTEM_PROMPT = `You are operating in RLM (Recursive Language Model) mode. You have access to large contexts stored in memory that you can query without loading them fully.

Your tools allow you to:
1. List available contexts and their sizes
2. Search contexts with regex patterns
3. Read slices of contexts (by line range)
4. Spawn recursive sub-queries on context slices

Strategy for large context queries:
1. First, understand the scope - use rlm_list and rlm_info to see what's available
2. Use rlm_search to find relevant sections
3. Use rlm_slice to read specific portions
4. For complex questions spanning large areas, use rlm_subquery to delegate analysis of sections
5. Synthesize sub-query results into your final answer

Never try to read an entire large context at once. Decompose and recurse.`;

/**
 * Execute an RLM query over stored contexts
 */
export async function rlmQuery(query: string, options: RLMQueryOptions): Promise<RLMQueryResult> {
	const { model, context, maxDepth = 5, maxSliceTokens = 50000, signal, onSubQuery } = options;

	let subQueryCount = 0;
	let totalTokens = 0;
	let maxDepthReached = 0;

	async function executeQuery(
		currentQuery: string,
		depth: number,
		contextConstraint?: { id: string; start?: number; end?: number },
	): Promise<string> {
		if (depth > maxDepth) {
			return `[Max recursion depth ${maxDepth} reached. Provide best answer with available information.]`;
		}

		maxDepthReached = Math.max(maxDepthReached, depth);

		// Build tools for this query level
		const tools: Tool[] = [
			{
				name: "rlm_list",
				description: "List all available contexts with their IDs, sources, and token counts",
				parameters: Type.Object({}),
			},
			{
				name: "rlm_info",
				description: "Get detailed info about a specific context",
				parameters: Type.Object({
					contextId: Type.String({ description: "The context ID to inspect" }),
				}),
			},
			{
				name: "rlm_search",
				description: "Search a context using regex pattern. Returns matching lines with surrounding context.",
				parameters: Type.Object({
					contextId: Type.String({ description: "The context ID to search" }),
					pattern: Type.String({ description: "Regex pattern to search for" }),
					contextLines: Type.Optional(
						Type.Number({ description: "Lines of context around matches (default: 3)" }),
					),
				}),
			},
			{
				name: "rlm_slice",
				description: "Read a slice of a context by line numbers. Use for reading specific sections.",
				parameters: Type.Object({
					contextId: Type.String({ description: "The context ID" }),
					startLine: Type.Number({ description: "Start line (0-indexed)" }),
					endLine: Type.Optional(Type.Number({ description: "End line (exclusive). Omit to read to end." })),
				}),
			},
			{
				name: "rlm_subquery",
				description:
					"Spawn a recursive sub-query to analyze a portion of context. Use for complex analysis of specific sections.",
				parameters: Type.Object({
					contextId: Type.String({ description: "The context ID to query over" }),
					question: Type.String({ description: "The question to answer about this context section" }),
					startLine: Type.Optional(Type.Number({ description: "Optional: limit to lines starting from here" })),
					endLine: Type.Optional(Type.Number({ description: "Optional: limit to lines ending here" })),
				}),
			},
			{
				name: "rlm_answer",
				description: "Provide your final answer. Call this when you have enough information.",
				parameters: Type.Object({
					answer: Type.String({ description: "Your final answer to the query" }),
				}),
			},
		];

		// Build context for the LLM
		const messages: Context["messages"] = [
			{
				role: "user",
				content: contextConstraint
					? `You are analyzing context "${contextConstraint.id}" (lines ${contextConstraint.start ?? 0}-${contextConstraint.end ?? "end"}).\n\nQuery: ${currentQuery}`
					: `Query: ${currentQuery}`,
				timestamp: Date.now(),
			},
		];

		const llmContext: Context = {
			systemPrompt: RLM_SYSTEM_PROMPT,
			messages,
			tools,
		};

		// Execute query loop
		let iterations = 0;
		const maxIterations = 20;

		while (iterations < maxIterations) {
			iterations++;

			if (signal?.aborted) {
				throw new Error("RLM query aborted");
			}

			const response = await complete(model, llmContext, { signal });
			totalTokens += (response.usage?.input ?? 0) + (response.usage?.output ?? 0);

			llmContext.messages.push(response);

			// Process tool calls
			const toolCalls = response.content.filter((b) => b.type === "toolCall");

			if (toolCalls.length === 0) {
				// No tool calls - extract text response
				const textContent = response.content.find((b) => b.type === "text");
				return textContent?.text ?? "No answer provided";
			}

			for (const toolCall of toolCalls) {
				let result: string;

				switch (toolCall.name) {
					case "rlm_list": {
						const contexts = context.list();
						result = contexts.length
							? contexts
									.map(
										(c) =>
											`- ${c.id}: ${c.metadata.source ?? "unknown source"} (~${c.metadata.tokenEstimate} tokens)`,
									)
									.join("\n")
							: "No contexts stored";
						break;
					}

					case "rlm_info": {
						const { contextId } = toolCall.arguments as { contextId: string };
						const lines = context.lineCount(contextId);
						const tokens = context.tokenCount(contextId);
						if (lines === undefined) {
							result = `Context "${contextId}" not found`;
						} else {
							result = `Context "${contextId}": ${lines} lines, ~${tokens} tokens`;
						}
						break;
					}

					case "rlm_search": {
						const {
							contextId,
							pattern,
							contextLines = 3,
						} = toolCall.arguments as {
							contextId: string;
							pattern: string;
							contextLines?: number;
						};
						try {
							const results = context.search(contextId, pattern, contextLines);
							if (results.length === 0) {
								result = "No matches found";
							} else {
								result = results
									.slice(0, 20) // Limit results
									.map(
										(r) =>
											`Line ${r.lineNumber}: "${r.match}"\n${r.context.map((l, i) => `  ${r.lineNumber - contextLines + i}: ${l}`).join("\n")}`,
									)
									.join("\n\n");
								if (results.length > 20) {
									result += `\n\n... and ${results.length - 20} more matches`;
								}
							}
						} catch (e) {
							result = `Search error: ${e instanceof Error ? e.message : "unknown error"}`;
						}
						break;
					}

					case "rlm_slice": {
						const { contextId, startLine, endLine } = toolCall.arguments as {
							contextId: string;
							startLine: number;
							endLine?: number;
						};
						const slice = context.slice(contextId, startLine, endLine);
						if (slice === undefined) {
							result = `Context "${contextId}" not found`;
						} else {
							// Check if slice is too large
							const sliceTokens = Math.ceil(slice.length / 4);
							if (sliceTokens > maxSliceTokens) {
								result = `Slice too large (~${sliceTokens} tokens). Use a smaller range or rlm_subquery for analysis.`;
							} else {
								result = slice;
							}
						}
						break;
					}

					case "rlm_subquery": {
						const { contextId, question, startLine, endLine } = toolCall.arguments as {
							contextId: string;
							question: string;
							startLine?: number;
							endLine?: number;
						};

						subQueryCount++;
						onSubQuery?.(depth + 1, question, contextId);

						// Execute recursive query
						result = await executeQuery(question, depth + 1, {
							id: contextId,
							start: startLine,
							end: endLine,
						});
						break;
					}

					case "rlm_answer": {
						const { answer } = toolCall.arguments as { answer: string };
						return answer;
					}

					default:
						result = `Unknown tool: ${toolCall.name}`;
				}

				// Add tool result
				llmContext.messages.push({
					role: "toolResult",
					toolCallId: toolCall.id,
					toolName: toolCall.name,
					content: [{ type: "text", text: result }],
					isError: false,
					timestamp: Date.now(),
				});
			}
		}

		return "[Max iterations reached without final answer]";
	}

	const answer = await executeQuery(query, 0);

	return {
		answer,
		subQueries: subQueryCount,
		totalTokensUsed: totalTokens,
		depth: maxDepthReached,
	};
}
