/**
 * RLM Context Storage
 *
 * Stores large contexts in memory, allowing the LLM to interact with them
 * via tools without loading the full content into the context window.
 */

export interface RLMContextEntry {
	id: string;
	content: string;
	metadata: {
		source?: string;
		mimeType?: string;
		tokenEstimate: number;
		createdAt: number;
	};
}

export interface RLMContext {
	/** Store content and get a reference ID */
	store(content: string, metadata?: Partial<RLMContextEntry["metadata"]>): string;

	/** Get full content by ID */
	get(id: string): string | undefined;

	/** Get a slice of content */
	slice(id: string, start: number, end?: number): string | undefined;

	/** Search content with regex or string */
	search(id: string, pattern: string | RegExp, contextLines?: number): SearchResult[];

	/** Get line count */
	lineCount(id: string): number | undefined;

	/** Get estimated token count */
	tokenCount(id: string): number | undefined;

	/** List all stored contexts */
	list(): RLMContextEntry[];

	/** Remove a context */
	remove(id: string): boolean;

	/** Clear all contexts */
	clear(): void;
}

export interface SearchResult {
	lineNumber: number;
	line: string;
	context: string[];
	match: string;
}

/**
 * Create an RLM context store
 */
export function createRLMContext(): RLMContext {
	const store = new Map<string, RLMContextEntry>();
	let idCounter = 0;

	function estimateTokens(text: string): number {
		// Rough estimate: ~4 chars per token for English text
		return Math.ceil(text.length / 4);
	}

	function generateId(): string {
		return `ctx_${++idCounter}_${Date.now().toString(36)}`;
	}

	return {
		store(content: string, metadata?: Partial<RLMContextEntry["metadata"]>): string {
			const id = generateId();
			store.set(id, {
				id,
				content,
				metadata: {
					source: metadata?.source,
					mimeType: metadata?.mimeType,
					tokenEstimate: estimateTokens(content),
					createdAt: Date.now(),
				},
			});
			return id;
		},

		get(id: string): string | undefined {
			return store.get(id)?.content;
		},

		slice(id: string, start: number, end?: number): string | undefined {
			const entry = store.get(id);
			if (!entry) return undefined;

			const lines = entry.content.split("\n");
			const sliced = lines.slice(start, end);
			return sliced.join("\n");
		},

		search(id: string, pattern: string | RegExp, contextLines = 2): SearchResult[] {
			const entry = store.get(id);
			if (!entry) return [];

			const lines = entry.content.split("\n");
			const regex = typeof pattern === "string" ? new RegExp(pattern, "gi") : pattern;
			const results: SearchResult[] = [];

			for (let i = 0; i < lines.length; i++) {
				const line = lines[i];
				const match = line.match(regex);
				if (match) {
					const contextStart = Math.max(0, i - contextLines);
					const contextEnd = Math.min(lines.length, i + contextLines + 1);
					results.push({
						lineNumber: i + 1,
						line,
						context: lines.slice(contextStart, contextEnd),
						match: match[0],
					});
				}
			}

			return results;
		},

		lineCount(id: string): number | undefined {
			const entry = store.get(id);
			if (!entry) return undefined;
			return entry.content.split("\n").length;
		},

		tokenCount(id: string): number | undefined {
			return store.get(id)?.metadata.tokenEstimate;
		},

		list(): RLMContextEntry[] {
			return Array.from(store.values()).map((entry) => ({
				...entry,
				content: `[${entry.metadata.tokenEstimate} tokens]`, // Don't expose full content in list
			}));
		},

		remove(id: string): boolean {
			return store.delete(id);
		},

		clear(): void {
			store.clear();
			idCounter = 0;
		},
	};
}
