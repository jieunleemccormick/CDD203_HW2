import argparse
import asyncio
import json
import re
import sys
from typing import Any

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, MolSurf, rdMolDescriptors
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen3-4B"

PROPERTY_ALIASES = {
    "molecular_weight": "Molecular weight",
    "logp": "Lipophilicity / hydrophobicity (logP)",
    "tpsa": "Topological polar surface area (TPSA)",
    "hbd": "Hydrogen bond donors",
    "hba": "Hydrogen bond acceptors",
    "rotatable_bonds": "Rotatable bonds",
    "rings": "Rings",
    "aromatic_rings": "Aromatic rings",
}

ALLOWED_PROPERTIES = set(PROPERTY_ALIASES)

SESSION_STATE: dict[str, Any] = {
    "last_smiles": None,
    "last_properties": [],
    "last_tone": "neutral",
}

RDLogger.DisableLog("rdApp.error")

REFERS_BACK = re.compile(
    r"\b(it|its|it's|that|this|same|previous|last|the molecule|the compound|that one)\b",
    re.IGNORECASE,
)

SCOPE_MESSAGE = (
    "I can only answer the eight supported RDKit property queries: "
    + ", ".join(PROPERTY_ALIASES.values())
    + "."
)


SYSTEM_PROMPT = """
You are an intent router for a chemistry Q&A agent. Your only job is to parse the
user's messy natural-language question into strict JSON. Do not answer chemistry
questions directly. Do not include markdown, code fences, or explanatory text.

Return exactly this JSON object:
{
  "intent": ["molecular_weight", "logp", "tpsa", "hbd", "hba", "rotatable_bonds", "rings", "aromatic_rings"],
  "smiles": ["SMILES strings found in the user input"],
  "out_of_scope": ["requested items that are not one of the allowed intents"],
  "needs_previous_smiles": true or false,
  "needs_previous_intent": true or false,
  "user_tone": "formal" or "casual" or "highly_punctuated" or "neutral"
}

Allowed intent mappings:
- molecular weight, MW, mol wt -> molecular_weight
- logP, lipophilicity, hydrophobicity, oily -> logp
- TPSA, polar surface area -> tpsa
- hydrogen bond donors, HBD, donors -> hbd
- hydrogen bond acceptors, HBA, acceptors -> hba
- rotatable bonds, flexibility -> rotatable_bonds
- number of rings, ring count -> rings
- aromatic rings, aromatic ring count -> aromatic_rings

Rules:
- Extract one or more SMILES strings exactly as written. Examples include CCO,
  CC(=O)O, c1ccccc1, C1CCCCC1, CCN(CC)CC, O=C(O)c1ccccc1.
- If the user uses pronouns like it, its, that molecule, same molecule, or does
  not provide a SMILES but asks for a property, set needs_previous_smiles=true.
- If the user provides a new SMILES but asks a follow-up like "what about CCO?"
  without naming a property, set needs_previous_intent=true.
- If a request is not one of the eight allowed properties, put it in
  out_of_scope instead of intent.
- Preserve multiple requested properties in intent.
- Detect highly_punctuated when the user uses lots of punctuation, all caps, or
  excited/slang phrasing.

Examples:
User: "What is the logP and TPSA for c1ccccc1??"
JSON: {"intent":["logp","tpsa"],"smiles":["c1ccccc1"],"out_of_scope":[],"needs_previous_smiles":false,"needs_previous_intent":false,"user_tone":"highly_punctuated"}

User: "What about its molecular weight?"
JSON: {"intent":["molecular_weight"],"smiles":[],"out_of_scope":[],"needs_previous_smiles":true,"needs_previous_intent":false,"user_tone":"neutral"}

User: "How about for CCO?"
JSON: {"intent":[],"smiles":["CCO"],"out_of_scope":[],"needs_previous_smiles":false,"needs_previous_intent":true,"user_tone":"casual"}

User: "Can you predict toxicity and solubility for CC(=O)O?"
JSON: {"intent":[],"smiles":["CC(=O)O"],"out_of_scope":["toxicity","solubility"],"needs_previous_smiles":false,"needs_previous_intent":false,"user_tone":"formal"}
""".strip()


def calculate_rdkit_properties(smiles: str, properties: list[str]) -> dict[str, Any]:
    """Validate a SMILES string and calculate the requested RDKit descriptors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "ok": False,
            "error": f"'{smiles}' is not a valid SMILES string. Please provide a valid SMILES string, such as CCO or c1ccccc1.",
        }

    values: dict[str, float | int] = {}
    for prop in properties:
        if prop == "molecular_weight":
            values[prop] = round(Descriptors.MolWt(mol), 3)
        elif prop == "logp":
            values[prop] = round(Crippen.MolLogP(mol), 3)
        elif prop == "tpsa":
            values[prop] = round(MolSurf.TPSA(mol), 3)
        elif prop == "hbd":
            values[prop] = Lipinski.NumHDonors(mol)
        elif prop == "hba":
            values[prop] = Lipinski.NumHAcceptors(mol)
        elif prop == "rotatable_bonds":
            values[prop] = Lipinski.NumRotatableBonds(mol)
        elif prop == "rings":
            values[prop] = Lipinski.RingCount(mol)
        elif prop == "aromatic_rings":
            values[prop] = rdMolDescriptors.CalcNumAromaticRings(mol)

    return {"ok": True, "smiles": smiles, "properties": values}


def run_mcp_server() -> None:
    """Expose the RDKit calculator through an official MCP stdio server."""
    try:
        # mcp>=2 (pinned 2.3.0 in environment.yml) renamed FastMCP to MCPServer.
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP  # mcp<2
        except ImportError as exc:
            raise SystemExit("The mcp package is required for --rdkit-mcp-server mode.") from exc

    mcp = FastMCP("rdkit-property-tools")

    @mcp.tool()
    def calculate_properties(smiles: str, properties: list[str]) -> str:
        """Calculate the allowed Homework 2 RDKit properties for a SMILES string."""
        clean_properties = [p for p in properties if p in ALLOWED_PROPERTIES]
        return json.dumps(calculate_rdkit_properties(smiles, clean_properties))

    mcp.run(transport="stdio")


async def call_rdkit_mcp(smiles: str, properties: list[str]) -> dict[str, Any]:
    """Call this file's MCP server over local stdio transport."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[__file__, "--rdkit-mcp-server"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                "calculate_properties",
                {"smiles": smiles, "properties": properties},
            )

    if not result.content:
        return {"ok": False, "error": "The RDKit MCP server returned no content."}

    text = result.content[0].text
    return json.loads(text)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from Qwen output, tolerating extra text."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).removesuffix("```").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def fallback_parse(prompt: str) -> dict[str, Any]:
    """Deterministic backup parser for common terms if the LLM emits bad JSON."""
    lower = prompt.lower()
    intent = []
    patterns = {
        "molecular_weight": r"\b(molecular weight|mol(?:ecular)? wt|mw)\b",
        "logp": r"\b(logp|lipophilicity|hydrophobicity|hydrophobic|oily)\b",
        "tpsa": r"\b(tpsa|polar surface area)\b",
        "hbd": r"\b(hbd|hydrogen bond donors?|donors?)\b",
        "hba": r"\b(hba|hydrogen bond acceptors?|acceptors?)\b",
        "rotatable_bonds": r"\b(rotatable bonds?|rotation|flexibility)\b",
        "rings": r"\b(ring count|number of rings|(?<!aromatic )rings?)\b",
        "aromatic_rings": r"\b(aromatic rings?|aromatic ring count)\b",
    }
    for prop, pattern in patterns.items():
        if re.search(pattern, lower):
            intent.append(prop)

    # Candidate extraction is intentionally broad; RDKit validation is the guardrail.
    candidates = re.findall(r"(?<![A-Za-z0-9])([A-Za-z0-9@+\-\[\]\(\)=#$\\/%.]+)(?![A-Za-z0-9])", prompt)
    smiles = []
    stop_words = {"what", "about", "for", "the", "its", "and", "or", "please", "can", "you"}
    for candidate in candidates:
        if candidate.lower() in stop_words or candidate.lower() in lower.split()[:2]:
            continue
        if Chem.MolFromSmiles(candidate) is not None:
            smiles.append(candidate)

    return {
        "intent": intent,
        "smiles": smiles,
        "out_of_scope": [],
        "needs_previous_smiles": not smiles and bool(intent),
        "needs_previous_intent": bool(smiles) and not intent,
        "user_tone": "highly_punctuated" if re.search(r"[!?]{2,}|[A-Z]{4,}", prompt) else "neutral",
    }


def normalize_parse(parsed: dict[str, Any], prompt: str) -> dict[str, Any]:
    intent = [p for p in parsed.get("intent", []) if p in ALLOWED_PROPERTIES]
    smiles = parsed.get("smiles", [])
    if isinstance(smiles, str):
        smiles = [smiles]

    # Guardrail: only keep SMILES the user actually typed. Qwen sometimes converts
    # names ("aspirin") into SMILES or formulas, which the assignment disallows.
    smiles = [s.strip() for s in smiles if isinstance(s, str) and s.strip() and s.strip() in prompt]

    out_of_scope = parsed.get("out_of_scope", [])
    if isinstance(out_of_scope, str):
        out_of_scope = [out_of_scope]
    out_of_scope = [o for o in out_of_scope if isinstance(o, str) and o.strip()]

    # Guardrail: only reuse the previous molecule when the user actually refers
    # back to it ("its TPSA", "that molecule"); otherwise ask for a SMILES.
    needs_previous_smiles = bool(parsed.get("needs_previous_smiles")) and bool(REFERS_BACK.search(prompt))

    return {
        "intent": intent,
        "smiles": smiles,
        "out_of_scope": out_of_scope,
        "needs_previous_smiles": needs_previous_smiles,
        "needs_previous_intent": bool(parsed.get("needs_previous_intent")),
        "user_tone": parsed.get("user_tone") or fallback_parse(prompt)["user_tone"],
    }


def resolve_context(parsed: dict[str, Any]) -> tuple[list[str], list[str], str | None]:
    smiles = parsed["smiles"]
    properties = parsed["intent"]

    if parsed["needs_previous_smiles"] and not smiles and SESSION_STATE["last_smiles"]:
        smiles = [SESSION_STATE["last_smiles"]]

    if parsed["needs_previous_intent"] and not properties and SESSION_STATE["last_properties"]:
        properties = SESSION_STATE["last_properties"]

    if not properties:
        # Off-topic text ("Hello!", "weather?") or a SMILES with no supported question.
        return smiles, [], SCOPE_MESSAGE
    if not smiles:
        return [], properties, "Please provide a valid SMILES string, such as CCO or c1ccccc1."

    return smiles, properties, None


def format_response(results: list[dict[str, Any]], tone: str) -> str:
    lines = []
    for result in results:
        if not result.get("ok"):
            lines.append(result["error"])
            continue

        lines.append(f"Results for {result['smiles']}:")
        for prop, value in result["properties"].items():
            lines.append(f"- {PROPERTY_ALIASES[prop]}: {value}")

    response = "\n".join(lines)
    if not any(r.get("ok") for r in results):
        return response
    if tone == "formal":
        return "Here are the requested RDKit descriptor calculations:\n" + response
    if tone in {"casual", "highly_punctuated"}:
        return "Sure, here you go:\n" + response
    return response


def load_qwen() -> tuple[Any, Any, str]:
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    return tokenizer, model, device


def parse_with_qwen(prompt: str, tokenizer: Any, model: Any, device: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    parsed = extract_json_object(response)
    if parsed is None:
        parsed = fallback_parse(prompt)
    return normalize_parse(parsed, prompt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Homework 2 chemical Q&A agent")
    parser.add_argument("--rdkit-mcp-server", action="store_true", help="Run RDKit tools as an MCP stdio server")
    parser.add_argument("--no-mcp", action="store_true", help="Use direct RDKit calls instead of MCP client calls")
    args = parser.parse_args()

    if args.rdkit_mcp_server:
        run_mcp_server()
        return

    tokenizer, model, device = load_qwen()
    print(f"Loaded {MODEL_ID} on {device}. Type 'quit' or 'exit' to stop.")

    while True:
        prompt = input("\nPrompt (type 'quit' to exit): ").strip()
        if prompt.lower() in {"quit", "exit"}:
            break
        if not prompt:
            continue

        parsed = parse_with_qwen(prompt, tokenizer, model, device)
        smiles_list, properties, clarification = resolve_context(parsed)

        if parsed["out_of_scope"] and not properties:
            print(SCOPE_MESSAGE)
            continue

        if clarification:
            print(clarification)
            continue

        results = []
        for smiles in smiles_list:
            if args.no_mcp:
                result = calculate_rdkit_properties(smiles, properties)
            else:
                try:
                    result = asyncio.run(call_rdkit_mcp(smiles, properties))
                except Exception:
                    result = calculate_rdkit_properties(smiles, properties)
            results.append(result)

        valid_results = [r for r in results if r.get("ok")]
        if valid_results:
            SESSION_STATE["last_smiles"] = valid_results[-1]["smiles"]
            SESSION_STATE["last_properties"] = properties
            SESSION_STATE["last_tone"] = parsed["user_tone"]

        response = format_response(results, parsed["user_tone"])
        if parsed["out_of_scope"]:
            # Answer the supported part, then explain what was skipped.
            response += (
                f"\n\nNote: I can't help with {', '.join(parsed['out_of_scope'])}. " + SCOPE_MESSAGE
            )
        print(response)


if __name__ == "__main__":
    main()
