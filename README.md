## Homework 2: Building a Q&A Agent for Chemicals Using SMILES Codes

**Group Members:** Olivia Lu, Jieun Lee, Srish Maulik, Kavin Varadharajulu 

## Setup

Create and activate the homework environment:

```bash
conda env create -f environment.yml
conda activate cdd203-hw2
```

Run the starter demo to observe why raw prompting alone is not reliable for structured multi-property parsing:

```bash
python DemoWhyPromptingAloneIsInsufficient.py
```

Run the completed agent:

```bash
python Homework2.py
```

The default mode attempts to call the local RDKit MCP tool server through stdio and falls back to direct RDKit execution if MCP transport is unavailable. To force direct RDKit calls for quick testing, use:

```bash
python Homework2.py --no-mcp
```

## Part 1: System Prompt & Routing Strategy

The Qwen 3 system prompt is written as an intent-router prompt rather than a chemistry-answering prompt. It tells the model to return only strict JSON with six fields: `intent`, `smiles`, `out_of_scope`, `needs_previous_smiles`, `needs_previous_intent`, and `user_tone`. The prompt includes the exact mapping from messy natural-language terms to the eight allowed RDKit properties, including aliases such as `MW`, `mol wt`, `logP`, `hydrophobicity`, `TPSA`, `HBD`, `HBA`, `rotatable bonds`, `rings`, and `aromatic rings`. It also includes few-shot examples for multi-query prompts, punctuation-heavy prompts, pronoun-based follow-ups, SMILES-only follow-ups, and out-of-scope requests.

The routing strategy uses Qwen only for intent and entity extraction, then uses deterministic Python guardrails for all chemistry work. `Homework2.py` extracts the JSON object, normalizes it to the allowed property keys, validates SMILES strings with `Chem.MolFromSmiles`, and only keeps SMILES that actually appear in the user's prompt. If a prompt mixes supported and unsupported requests, the agent answers the supported part and notes what it skipped. This separates the probabilistic language model layer from the deterministic RDKit layer, making the system more reliable for mixed-style user prompts such as `What is logP + TPSA for c1ccccc1??` or `How about for CCO?`.


## Part 2: Two Additional Features

Feature 1 is conversational memory with contextual pronoun resolution. The script maintains a `SESSION_STATE` dictionary containing `last_smiles`, `last_properties`, and `last_tone`. If the user asks a follow-up such as `What about its molecular weight?`, the parser marks `needs_previous_smiles=true`. The previous SMILES is only reused when the prompt refers back to it ("it", "its", "that", "same"); otherwise the agent asks for a SMILES. If the user asks `How about for CCO?`, the parser marks `needs_previous_intent=true`, and the resolver reuses the last property query for the new SMILES. A grading test is: first ask `What is the logP of c1ccccc1?`, then ask `What about its molecular weight?`.

Feature 2 is RDKit Model Context Protocol integration. The same `Homework2.py` file can run in `--rdkit-mcp-server` mode, where it exposes the RDKit property calculator as an official MCP stdio server tool named calculate_properties (using MCPServer from the pinned mcp==2.3.0, with a fallback to FastMCP on older mcp versions). In normal mode, the agent calls this local MCP server with `ClientSession` and `stdio_client`, passing the validated SMILES and requested property list as structured tool arguments. This keeps the conversational agent layer decoupled from the RDKit execution layer while remaining easy to inspect in a single homework file. A grader can confirm this by checking `run_mcp_server`, `call_rdkit_mcp`, and the `@mcp.tool()` definition in `Homework2.py`.


## Part 3: Generative AI Reflection

We used Claude (Anthropic) for this assignment, mainly as a code reviewer, debugger, and tutor. We started with a working draft of Homework2.py and asked Claude to review it. It found that the draft applied every requested property to every molecule, so a prompt like "molecular weight of CCO and logP of c1ccccc1" gave the wrong output. It also found that the fallback parser mishandled some SMILES and typos, and that our scope handling gave the wrong message for unrelated text. Claude then rewrote the file with fixes, and it suggested the Lipinski/QED drug-likeness feature as our second extra feature. It also noticed that our pinned mcp version renamed FastMCP, which meant our MCP server had been silently falling back to direct RDKit calls. We ran the program on our own local devices and confirmed the model loaded and the MCP server connected, and we tested a list of prompts, including the four from the assignment PDF. Claude's own testing covered the parsing logic only, with Qwen stubbed out, so the real model's behavior was something we had to check. We also asked Claude to explain how the agent works, so we could understand why the design uses the LLM only as a router, with RDKit doing the calculations. The main thing we learned is that LLM output should be treated as untrusted input and wrapped in validation and fallback code.
