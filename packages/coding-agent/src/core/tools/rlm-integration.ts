/**
 * RLM Integration for Pi Coding Agent
 *
 * This module integrates RLM (Recursive Language Models) capabilities
 * into the coding agent, allowing it to efficiently process large
 * files and codebases without hitting context limits.
 *
 * Usage:
 * 1. Import and create RLM tools
 * 2. Add tools to the agent's tool list
 * 3. Handle tool calls in the agent loop
 */

import { type Api, createRLMTools, type Model, type RLMTools } from "@mariozechner/pi-ai";

export interface RLMIntegrationOptions {
	/** Function to get the current model */
	getModel: () => Model<Api>;

	/** Abort signal for cancellation */
	signal?: AbortSignal;

	/** Whether to log RLM activity */
	verbose?: boolean;

	/** Custom logger */
	log?: (message: string) => void;
}

export interface RLMIntegration {
	/** The RLM tools instance */
	rlmTools: RLMTools;

	/** Check if a tool name is an RLM tool */
	isRLMTool(name: string): boolean;

	/** Handle an RLM tool call */
	handleToolCall(name: string, args: Record<string, unknown>): Promise<string>;
}

const RLM_TOOL_NAMES = ["rlm_store", "rlm_store_file", "rlm_query", "rlm_list", "rlm_clear"];

/**
 * Create RLM integration for the coding agent
 */
export function createRLMIntegration(options: RLMIntegrationOptions): RLMIntegration {
	const { getModel, signal, verbose = false, log = console.log } = options;

	const rlmTools = createRLMTools({
		getModel,
		signal,
		onSubQuery: verbose
			? (depth: number, query: string, contextId: string) => {
					log(`[RLM] Depth ${depth}: Querying "${contextId}" - "${query.slice(0, 50)}..."`);
				}
			: undefined,
		onStore: verbose
			? (id: string, tokens: number, source?: string) => {
					log(`[RLM] Stored ${tokens} tokens as ${id}${source ? ` from ${source}` : ""}`);
				}
			: undefined,
	});

	return {
		rlmTools,

		isRLMTool(name: string): boolean {
			return RLM_TOOL_NAMES.includes(name);
		},

		async handleToolCall(name: string, args: Record<string, unknown>): Promise<string> {
			return rlmTools.handleToolCall(name, args);
		},
	};
}

/**
 * Example system prompt addition for RLM-enabled agents
 */
export const RLM_SYSTEM_PROMPT_ADDITION = `
## RLM (Recursive Language Model) Mode

You have access to RLM tools for processing large files and codebases efficiently:

- **rlm_store**: Store large content in RLM memory for later querying
- **rlm_store_file**: Store a file's content in RLM memory
- **rlm_query**: Ask questions about stored content - uses recursive decomposition to handle huge contexts
- **rlm_list**: See what's currently stored in RLM memory
- **rlm_clear**: Clear stored contexts when done

**When to use RLM:**
- Analyzing files larger than ~50K tokens
- Questions spanning multiple large files
- "Find all X in the codebase" type queries
- Complex analysis of large documents

**When NOT to use RLM:**
- Small files you can read directly
- Simple, localized questions
- When you already have the relevant context

**Strategy:**
1. For large file analysis: rlm_store_file → rlm_query
2. For codebase-wide queries: Store relevant files → rlm_query across all
3. Always rlm_clear when done to free memory
`;
