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

## Part 2: Two Additional Features

## Part 3: Generative AI Reflection
