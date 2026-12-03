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

Add `--debug` to print Qwen's raw JSON and the checked plan on each turn, or type `help` at the prompt for example questions.

## Part 1: System Prompt & Routing Strategy

The Qwen 3 system prompt is written as an intent-router prompt rather than a chemistry-answering prompt. It tells the model to return only strict JSON of the form `{"queries": [{"smiles", "properties", "other"}], "out_of_scope": [...]}`, with one query per molecule holding only the properties asked about that molecule, so `MW of CCO and logP of c1ccccc1` returns two answers rather than four. The prompt includes the exact mapping from messy natural-language terms to the eight allowed RDKit properties, including aliases such as `MW`, `mol wt`, `logP`, `hydrophobicity`, `TPSA`, `HBD`, `HBA`, `rotatable bonds`, `rings`, and `aromatic rings`. It also includes few-shot examples for multi-query prompts, punctuation-heavy prompts, pronoun-based follow-ups, SMILES-only follow-ups, and out-of-scope requests. The prompt also lists common misspellings (`wght`, `lphilicity`), a `drug_likeness` intent, and examples of chemical names given instead of SMILES.

The routing strategy uses Qwen only for intent and entity extraction, then uses deterministic Python guardrails for all chemistry work. `Homework2.py` extracts the JSON object, normalizes it to the allowed property keys, validates SMILES strings with `Chem.MolFromSmiles`, and only keeps SMILES that actually appear in the user's prompt. If a prompt mixes supported and unsupported requests, the agent answers the supported part and notes what it skipped. This separates the probabilistic language model layer from the deterministic RDKit layer, making the system more reliable for mixed-style user prompts such as `What is logP + TPSA for c1ccccc1??` or `How about for CCO?`. A word-by-word `difflib` fuzzy match rescues misspelled property names, and if Qwen's output is unusable, a rule-based backup parser pairs each property with the SMILES that follows it.


## Part 2: Two Additional Features

Feature 1 is conversational memory with contextual pronoun resolution. The script maintains a `SESSION_STATE` dictionary containing `last_smiles` and `last_properties`. If the user asks a follow-up such as `What about its molecular weight?`, the parser returns a query with no SMILES. The previous SMILES is only reused when the prompt refers back to it ("it", "its", "that", "same"); otherwise the agent asks for a SMILES. If the user asks `How about for CCO?`, the parser returns `CCO` with no properties, and the resolver reuses the last property query for the new SMILES. A grading test is: first ask `What is the logP of c1ccccc1?`, then ask `What about its molecular weight?`.

Feature 2 is a drug-likeness check using Lipinski's Rule of 5 and QED. When the user asks whether a molecule is drug-like, or mentions Lipinski, the rule of five, or QED, the agent checks MW ≤ 500, logP ≤ 5, H-bond donors ≤ 5 and acceptors ≤ 10, counts violations (one is allowed), and adds RDKit's QED score (0–1) with a one-line verdict. It is added as a `drug_likeness` intent in the system prompt and a second MCP tool, uses only RDKit, and works with memory. A grading test is: ask `Is CC(=O)Oc1ccccc1C(=O)O drug-like?`, then `How about for CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)O?`.

Extra credit: RDKit Model Context Protocol integration. The same `Homework2.py` file can run in `--rdkit-mcp-server` mode, where it exposes the RDKit tools `calculate_properties` and `drug_likeness` through an official MCP stdio server (using MCPServer from the pinned mcp==2.3.0, with a fallback to FastMCP on older mcp versions). In normal mode, the agent starts this local MCP server once and calls it with `ClientSession` and `stdio_client`, passing the validated SMILES and requested property list as structured tool arguments. This keeps the conversational agent layer decoupled from the RDKit execution layer while remaining easy to inspect in a single homework file. A grader can confirm this by checking `run_mcp_server`, `open_tools`, and the `@server.tool()` definitions in `Homework2.py`. The reply's opening and closing lines also mirror the user's tone (excited, casual, or formal) while the values stay the same.


## Part 3: Generative AI Reflection

We wrote the first version ourselves, then used Claude (Anthropic) to review it against the assignment. It found that prompts asking for different properties of two molecules computed every property for every molecule, and that our MCP fallback could hide failures. It then helped us restructure the router output into molecule–property pairs, add typo handling and a backup parser, add the drug-likeness feature, and test the agent on hand-written cases and the real Qwen3-4B model. AI was most useful for surfacing edge cases we had missed; we still checked each change against the assignment ourselves.
