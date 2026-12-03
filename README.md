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

The routing strategy uses Qwen only for intent and entity extraction; all chemistry is done by deterministic Python guardrails and RDKit. `Homework2.py` extracts the JSON object (with a regex-based backup parser if Qwen returns malformed JSON) and keeps only the eight allowed property keys. It also keeps only SMILES strings that literally appear in the user's prompt, because in testing Qwen sometimes turned names like "aspirin" into a formula (`C9H8O4`) or a SMILES the user never typed. Each SMILES is then validated with `Chem.MolFromSmiles`, and an invalid one gets a request for a valid SMILES. Routing is a small decision tree: no supported property → reply that the agent only answers the eight queries (this covers `Hello!` and `What's the weather?`); a property but no SMILES → ask for a valid SMILES; a property and a SMILES → call RDKit. When a prompt mixes supported and unsupported requests (e.g., `MW and toxicity of CCO`), the agent answers the supported part and adds a note about what it skipped. Keeping the probabilistic language layer apart from the deterministic RDKit layer means all four phrasings in the assignment (`Calculate the molecular weight of CCO and logP of c1ccccc1.`, `what is molecular wght of CCO……and lphilicity of::: c1ccccc1??????!!!!!!!`, etc.) give identical answers.


## Part 2: Two Additional Features

Feature 1 is conversational memory with contextual pronoun resolution. The script maintains a `SESSION_STATE` dictionary containing `last_smiles`, `last_properties`, and `last_tone`. If the user asks a follow-up such as `What about its molecular weight?`, the parser marks `needs_previous_smiles=true`, and the resolver reuses the previous molecule. If the user asks `How about for CCO?`, the parser marks `needs_previous_intent=true`, and the resolver reuses the last property query for the new SMILES. To avoid answering about the wrong molecule, the previous SMILES is reused only when the prompt actually refers back to it ("it", "its", "that", "same", "the molecule"), checked with a regex rather than left to Qwen. A bare `What is the molecular weight?` therefore asks for a SMILES instead of silently reusing an old one. A grading test is: first ask `What is the logP of c1ccccc1?`, then ask `What about its molecular weight?`.

Feature 2 is RDKit Model Context Protocol integration. The same `Homework2.py` file can run in `--rdkit-mcp-server` mode, where it exposes the RDKit property calculator as an official MCP stdio server tool named `calculate_properties` (`MCPServer` in the pinned `mcp==2.3.0`; the code falls back to `FastMCP` on `mcp<2`). In normal mode, the agent calls this local MCP server with `ClientSession` and `stdio_client`, passing the validated SMILES and requested property list as structured tool arguments. This keeps the conversational agent layer decoupled from the RDKit execution layer while remaining easy to inspect in a single homework file. A grader can confirm this by checking `run_mcp_server`, `call_rdkit_mcp`, and the `@mcp.tool()` definition in `Homework2.py`. The pinned `mcp` 2.x renamed `FastMCP` to `MCPServer`; we handle both names. To confirm MCP is actually used, run `python Homework2.py --no-mcp` and compare: the MCP path is slower per molecule (about 7 seconds) because each call starts a new server process.

**Tone mimicking (extra credit):** Qwen also labels the user's tone as `formal`, `casual`, `highly_punctuated`, or `neutral`, and the response header changes to match. `Dear assistant, could you kindly…` gets "Here are the requested RDKit descriptor calculations:", while `YO WHATS THE MW OF CCO!!!!` gets "Sure, here you go:".


## Part 3: Generative AI Reflection
