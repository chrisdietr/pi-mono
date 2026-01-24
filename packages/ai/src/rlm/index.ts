/**
 * Recursive Language Models (RLM) for pi-ai
 *
 * Based on: https://arxiv.org/abs/2512.24601v1
 *
 * RLMs allow processing of essentially unbounded context by recursively
 * decomposing queries over large inputs stored in memory, rather than
 * loading everything into the LLM's context window.
 */

export { createRLMContext, RLMContext } from "./context.js";
export { RLMQueryOptions, RLMQueryResult, rlmQuery } from "./query.js";
export { createRLMTools, RLMTools } from "./tools.js";
