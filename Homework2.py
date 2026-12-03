# ---------------------------------------------------------------------------
# Homework 2 - Chemical Q&A agent for SMILES strings
# ---------------------------------------------------------------------------
# Each turn:
#   1. Qwen3-4B turns the question into a JSON plan: which SMILES goes with
#      which properties (system prompt = TODO 1).
#   2. Python checks the plan (SMILES must be typed by the user, typos are
#      fuzzy-matched) and fills in follow-ups from memory.
#   3. RDKit computes the answers through a local MCP server, and Python
#      writes the reply in the user's tone (TODO 2).
#
# Usage: python Homework2.py [--no-mcp] [--debug]
# ---------------------------------------------------------------------------

import argparse
import asyncio
import difflib
import json
import logging
import os
import re
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdMolDescriptors

# torch and transformers are imported inside load_qwen(), so the MCP server
# subprocess (which only needs RDKit) starts in about a second.

RDLogger.DisableLog("rdApp.*")  # keep RDKit parse errors out of the chat

MODEL_ID = "Qwen/Qwen3-4B"

# ---------------------------------------------------------------------------
# Supported queries
# ---------------------------------------------------------------------------
# key -> (label shown to the user, unit)
CORE_PROPERTIES: dict[str, tuple[str, str]] = {
    "molecular_weight": ("Molecular weight", " g/mol"),
    "logp": ("logP (lipophilicity)", ""),
    "tpsa": ("Topological polar surface area (TPSA)", " Å²"),
    "hbd": ("Hydrogen bond donors", ""),
    "hba": ("Hydrogen bond acceptors", ""),
    "rotatable_bonds": ("Rotatable bonds", ""),
    "rings": ("Rings", ""),
    "aromatic_rings": ("Aromatic rings", ""),
}
DRUG_LIKENESS = "drug_likeness"  # extra feature #2
ALLOWED_PROPERTIES = list(CORE_PROPERTIES) + [DRUG_LIKENESS]

SCOPE_MESSAGE = (
    "I can only answer these 8 questions about a SMILES string: molecular weight, "
    "logP (lipophilicity), TPSA, hydrogen bond donors, hydrogen bond acceptors, "
    "rotatable bonds, number of rings, and number of aromatic rings. "
    '(I can also run a drug-likeness check, e.g. "Is CCO drug-like?")'
)
NEED_SMILES_MESSAGE = "Please provide a valid SMILES string (for example CCO or c1ccccc1)."

HELP_MESSAGE = """Ask me about a molecule using its SMILES string, in any wording. Examples:
  - What is the molecular weight of CCO and the logP of c1ccccc1?
  - tpsa + h-bond donors for CC(=O)O pls
  - How about for CCN?            (repeats your last question for a new molecule)
  - What about its rotatable bonds? (asks about the last molecule again)
  - Is CC(=O)Oc1ccccc1C(=O)O drug-like?   (Lipinski Rule of 5 + QED check)
Type 'quit' to exit."""

# Words and phrases a user might use for each property. Used to rescue typos
# ("wght", "lphilicity") with fuzzy matching, and by the backup parser.
KEYWORDS: dict[str, str] = {
    "molecular weight": "molecular_weight", "mol weight": "molecular_weight",
    "mol wt": "molecular_weight", "molecular wt": "molecular_weight",
    "molecular mass": "molecular_weight", "molar mass": "molecular_weight",
    "weight": "molecular_weight", "mw": "molecular_weight",
    "logp": "logp", "log p": "logp", "clogp": "logp", "lipophilicity": "logp",
    "lipophilic": "logp", "hydrophobicity": "logp", "hydrophobic": "logp",
    "partition coefficient": "logp",
    "tpsa": "tpsa", "psa": "tpsa", "polar surface area": "tpsa",
    "topological polar surface area": "tpsa",
    "hydrogen bond donors": "hbd", "hydrogen bond donor": "hbd",
    "h bond donors": "hbd", "h bond donor": "hbd", "hbd": "hbd",
    "donors": "hbd", "donor": "hbd",
    "hydrogen bond acceptors": "hba", "hydrogen bond acceptor": "hba",
    "h bond acceptors": "hba", "h bond acceptor": "hba", "hba": "hba",
    "acceptors": "hba", "acceptor": "hba",
    "rotatable bonds": "rotatable_bonds", "rotatable bond": "rotatable_bonds",
    "rotatable": "rotatable_bonds", "rotors": "rotatable_bonds",
    "flexibility": "rotatable_bonds",
    "number of rings": "rings", "ring count": "rings", "rings": "rings", "ring": "rings",
    "aromatic rings": "aromatic_rings", "aromatic ring": "aromatic_rings",
    "number of aromatic rings": "aromatic_rings", "aromatic ring count": "aromatic_rings",
    "drug likeness": "drug_likeness", "druglikeness": "drug_likeness",
    "drug like": "drug_likeness", "druglike": "drug_likeness",
    "lipinski": "drug_likeness", "rule of five": "drug_likeness",
    "rule of 5": "drug_likeness", "qed": "drug_likeness",
    "oral bioavailability": "drug_likeness",
}
KEYWORD_NAMES = list(KEYWORDS)
FUZZY_CUTOFF = 0.8
# Ordinary words that are close enough to a keyword to cause false matches.
FUZZY_STOPWORDS = {"what", "with", "that", "this", "than", "then", "right", "eight", "height", "being", "doing"}

# ---------------------------------------------------------------------------
# Memory (extra feature #1)
# ---------------------------------------------------------------------------
SESSION_STATE: dict[str, Any] = {"last_smiles": None, "last_properties": []}

# "its TPSA", "that molecule", "the same one" -> reuse the last molecule.
REFERS_BACK = re.compile(
    r"\b(it|its|it's|that|this|same|previous|last|the molecule|the compound|that one|this one)\b",
    re.IGNORECASE,
)
# "How about for CCO?", "and for CCN", "now c1ccccc1" -> reuse the last question.
FOLLOW_UP = re.compile(
    r"^\s*(and|also|now|then|ok|okay|so)\b"
    r"|\b(how about|what about|and for|same for|same thing|same question|now for|instead|too|as well)\b",
    re.IGNORECASE,
)


def reset_memory() -> None:
    SESSION_STATE["last_smiles"] = None
    SESSION_STATE["last_properties"] = []


# ---------------------------------------------------------------------------
# System prompt for Qwen                                              [TODO 1]
# ---------------------------------------------------------------------------
# Qwen is used only as a parser: it never computes chemistry. A small model
# guesses numbers badly (see DemoWhyPromptingAloneIsInsufficient.py) but is
# good at turning messy text into a fixed JSON shape.
SYSTEM_PROMPT = """
You are the input parser for a chemistry tool. Convert the user's message into ONE JSON object.
Output only the JSON: no explanation, no markdown, no code fences. Never answer the question yourself.

JSON format:
{"queries": [{"smiles": "<SMILES copied from the message, or empty string>", "properties": ["<property key>"], "other": ["<requested things that are not property keys>"]}], "out_of_scope": ["<requests not tied to any molecule>"]}

Property keys (use only these exact keys):
- molecular_weight: molecular weight, MW, mol. weight, molar mass, mass, how heavy
- logp: logP, lipophilicity, hydrophobicity, how greasy or oily, partition coefficient
- tpsa: TPSA, topological polar surface area, polar surface area, PSA
- hbd: hydrogen bond donors, H-bond donors, HBD, donors
- hba: hydrogen bond acceptors, H-bond acceptors, HBA, acceptors
- rotatable_bonds: rotatable bonds, rotors, flexibility
- rings: number of rings, ring count, rings
- aromatic_rings: aromatic rings, number of aromatic rings
- drug_likeness: drug-likeness, drug-like, Lipinski, rule of five, QED, oral bioavailability

Rules:
1. Make one query per molecule. Pair each molecule ONLY with the properties asked about that molecule.
   If the same properties are asked for several molecules together ("MW and logP of A and B"), give each of those molecules all of those properties.
2. Copy each SMILES exactly as typed, character for character, without surrounding punctuation (? ! : . , quotes).
   Never invent a SMILES. Never convert a chemical name (aspirin, water, caffeine) into a SMILES. Never repair a SMILES that looks wrong.
3. Users make typos and use abbreviations (wght, moleculr weight, lphilicity, lipophilcity, polr surface, acceptrs, aromatc, rotatble). Map them to the closest property key.
4. A property asked without any SMILES ("its logP", "what is the TPSA?", "MW of aspirin") gets "smiles": "".
5. A SMILES given with no property ("How about for CCO?") gets "properties": [].
6. Anything else (toxicity, solubility, boiling point, pKa, synthesis, jokes, greetings) goes in "other" of that molecule's query, or in "out_of_scope" if no molecule is involved.

Examples:
User: Calculate the TPSA of CCN and the number of rings of c1ccncc1.
{"queries": [{"smiles": "CCN", "properties": ["tpsa"], "other": []}, {"smiles": "c1ccncc1", "properties": ["rings"], "other": []}], "out_of_scope": []}

User: what is the moleculr wght and lipophilcity of CC(=O)O????!!!
{"queries": [{"smiles": "CC(=O)O", "properties": ["molecular_weight", "logp"], "other": []}], "out_of_scope": []}

User: Could you give me the HBD and HBA for CCO and Oc1ccccc1?
{"queries": [{"smiles": "CCO", "properties": ["hbd", "hba"], "other": []}, {"smiles": "Oc1ccccc1", "properties": ["hbd", "hba"], "other": []}], "out_of_scope": []}

User: mol. wt of CCCl...and aromatc rings of:: c1ccc2ccccc2c1???
{"queries": [{"smiles": "CCCl", "properties": ["molecular_weight"], "other": []}, {"smiles": "c1ccc2ccccc2c1", "properties": ["aromatic_rings"], "other": []}], "out_of_scope": []}

User: What about its rotatable bonds?
{"queries": [{"smiles": "", "properties": ["rotatable_bonds"], "other": []}], "out_of_scope": []}

User: How about for CCN?
{"queries": [{"smiles": "CCN", "properties": [], "other": []}], "out_of_scope": []}

User: Is CC(=O)Oc1ccccc1C(=O)O drug-like?
{"queries": [{"smiles": "CC(=O)Oc1ccccc1C(=O)O", "properties": ["drug_likeness"], "other": []}], "out_of_scope": []}

User: What's the boiling point and molecular weight of CCCC?
{"queries": [{"smiles": "CCCC", "properties": ["molecular_weight"], "other": ["boiling point"]}], "out_of_scope": []}

User: What is the molecular weight of aspirin?
{"queries": [{"smiles": "", "properties": ["molecular_weight"], "other": []}], "out_of_scope": []}

User: Tell me a joke.
{"queries": [], "out_of_scope": ["joke"]}
""".strip()


# ---------------------------------------------------------------------------
# RDKit tools (served over MCP, or called directly with --no-mcp)
# ---------------------------------------------------------------------------
def invalid_smiles_error(smiles: str) -> dict[str, Any]:
    return {
        "ok": False,
        "smiles": smiles,
        "error": f"'{smiles}' is not a valid SMILES string. {NEED_SMILES_MESSAGE}",
    }


def calculate_rdkit_properties(smiles: str, properties: list[str]) -> dict[str, Any]:
    """Validate a SMILES string and calculate the requested core descriptors."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return invalid_smiles_error(smiles)

    calculators = {
        "molecular_weight": lambda m: round(Descriptors.MolWt(m), 4),
        "logp": lambda m: round(Crippen.MolLogP(m), 4),
        "tpsa": lambda m: round(rdMolDescriptors.CalcTPSA(m), 4),
        "hbd": Lipinski.NumHDonors,
        "hba": Lipinski.NumHAcceptors,
        "rotatable_bonds": Lipinski.NumRotatableBonds,
        "rings": rdMolDescriptors.CalcNumRings,
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings,
    }
    values = {p: calculators[p](mol) for p in properties if p in calculators}
    return {"ok": True, "smiles": smiles, "properties": values}


def check_drug_likeness(smiles: str) -> dict[str, Any]:
    """Extra feature #2: Lipinski Rule of 5 plus the QED drug-likeness score."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return invalid_smiles_error(smiles)

    rules = [
        ("Molecular weight", round(Descriptors.MolWt(mol), 4), 500, " g/mol"),
        ("logP", round(Crippen.MolLogP(mol), 4), 5, ""),
        ("H-bond donors", Lipinski.NumHDonors(mol), 5, ""),
        ("H-bond acceptors", Lipinski.NumHAcceptors(mol), 10, ""),
    ]
    checks = [
        {"name": name, "value": value, "limit": limit, "unit": unit, "passes": value <= limit}
        for name, value, limit, unit in rules
    ]
    violations = sum(not c["passes"] for c in checks)
    qed_score = round(QED.qed(mol), 3)

    if violations <= 1 and qed_score >= 0.5:
        verdict = "Looks drug-like: it meets the Rule of 5 and has a good QED score."
    elif violations <= 1:
        verdict = "Meets the Rule of 5, but its QED score is low, so it is only weakly drug-like."
    else:
        verdict = f"Probably not orally drug-like: it breaks {violations} Rule of 5 limits (at most 1 is allowed)."

    return {
        "ok": True,
        "smiles": smiles,
        "checks": checks,
        "violations": violations,
        "passes_rule_of_5": violations <= 1,
        "qed": qed_score,
        "verdict": verdict,
    }


def run_mcp_server() -> None:
    """Expose the RDKit tools through an MCP server on stdio."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    logging.getLogger("mcp").setLevel(logging.WARNING)
    try:
        # mcp>=2 (pinned 2.3.0 in environment.yml) renamed FastMCP to MCPServer.
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP as MCPServer  # mcp<2

    server = MCPServer("rdkit-property-tools")

    @server.tool()
    def calculate_properties(smiles: str, properties: list[str]) -> str:
        """Calculate RDKit descriptors for a SMILES string. Allowed properties:
        molecular_weight, logp, tpsa, hbd, hba, rotatable_bonds, rings, aromatic_rings."""
        wanted = [p for p in properties if p in CORE_PROPERTIES]
        return json.dumps(calculate_rdkit_properties(smiles, wanted))

    @server.tool()
    def drug_likeness(smiles: str) -> str:
        """Lipinski Rule of 5 check and QED drug-likeness score for a SMILES string."""
        return json.dumps(check_drug_likeness(smiles))

    server.run(transport="stdio")


class LocalTools:
    """Calls RDKit directly (used with --no-mcp, or if the MCP server won't start)."""

    label = "direct RDKit calls"

    async def calculate(self, smiles: str, properties: list[str]) -> dict[str, Any]:
        return calculate_rdkit_properties(smiles, properties)

    async def drug_likeness(self, smiles: str) -> dict[str, Any]:
        return check_drug_likeness(smiles)


class MCPTools:
    """Calls RDKit through the MCP server started in open_tools()."""

    label = "RDKit MCP server (stdio)"

    def __init__(self, session: Any) -> None:
        self.session = session

    async def _call(self, tool: str, arguments: dict[str, Any], local_fn: Any) -> dict[str, Any]:
        try:
            result = await self.session.call_tool(tool, arguments)
            text = result.content[0].text
            if getattr(result, "is_error", False) or getattr(result, "isError", False):
                raise RuntimeError(text)
            return json.loads(text)
        except Exception as exc:  # report it, then still answer the user
            print(f"[warning] MCP tool '{tool}' failed ({exc}); using direct RDKit instead.", file=sys.stderr)
            return local_fn(**arguments)

    async def calculate(self, smiles: str, properties: list[str]) -> dict[str, Any]:
        return await self._call(
            "calculate_properties", {"smiles": smiles, "properties": properties}, calculate_rdkit_properties
        )

    async def drug_likeness(self, smiles: str) -> dict[str, Any]:
        return await self._call("drug_likeness", {"smiles": smiles}, check_drug_likeness)


@asynccontextmanager
async def open_tools(use_mcp: bool):
    """Start one MCP server subprocess for the whole chat session."""
    if not use_mcp:
        yield LocalTools()
        return

    stack = AsyncExitStack()
    tools: Any = None
    try:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        params = StdioServerParameters(
            command=sys.executable,
            args=[os.path.abspath(__file__), "--rdkit-mcp-server"],
            env=dict(os.environ),
        )
        read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        tools = MCPTools(session)
    except Exception as exc:
        try:
            await stack.aclose()
        except BaseException:
            pass
        print(f"[warning] Could not start the RDKit MCP server ({exc}); using direct RDKit instead.", file=sys.stderr)

    if tools is None:
        yield LocalTools()
        return
    try:
        yield tools
    finally:
        try:
            await stack.aclose()
        except BaseException:
            pass


async def run_query(tools: Any, smiles: str, properties: list[str]) -> dict[str, Any]:
    """Run every tool one (molecule, properties) pair needs and merge the results."""
    result: dict[str, Any] = {"ok": True, "smiles": smiles, "properties": {}}
    core = [p for p in properties if p in CORE_PROPERTIES]
    if core:
        calc = await tools.calculate(smiles, core)
        if not calc.get("ok"):
            return calc
        result["properties"] = calc["properties"]
    if DRUG_LIKENESS in properties:
        report = await tools.drug_likeness(smiles)
        if not report.get("ok"):
            return report
        result["drug_likeness"] = report
    return result


# ---------------------------------------------------------------------------
# Turning Qwen's output into a checked plan
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def fuzzy_keyword(phrase: str) -> str | None:
    """Typo-tolerant keyword lookup.

    Multi-word phrases are compared word by word, so a shared "number of" or
    "molecular" is not enough: "number of bonds" must not become "number of
    rings", and "molecular formula" must not become "molecular weight".
    """
    if len(phrase) < 4 or phrase in FUZZY_STOPWORDS:
        return None
    words = phrase.split()
    best_key, best_score = None, 0.0
    for name in KEYWORD_NAMES:
        name_words = name.split()
        if len(words) == 1:
            if phrase == name.replace(" ", ""):  # "molecularweight", "hbond donors"
                return KEYWORDS[name]
            if len(name_words) != 1:
                continue
            score = similarity(phrase, name)
            if score < FUZZY_CUTOFF:
                continue
        elif len(words) == len(name_words):
            scores = [1.0 if a == b else similarity(a, b) if len(a) >= 3 else 0.0 for a, b in zip(words, name_words)]
            if min(scores) < 0.75:
                continue
            score = sum(scores) / len(scores)
        else:
            continue
        if score > best_score:
            best_key, best_score = KEYWORDS[name], score
    return best_key


def match_keyword(term: Any) -> str | None:
    """Map a property name, synonym or misspelling to a property key."""
    if not isinstance(term, str):
        return None
    text = normalize_text(term)
    if not text:
        return None
    if text.replace(" ", "_") in ALLOWED_PROPERTIES:
        return text.replace(" ", "_")
    if text in KEYWORDS:
        return KEYWORDS[text]
    return fuzzy_keyword(text)


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def clean_smiles(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().strip(".,;:!?\"'`…").strip()


def find_smiles(text: str) -> list[tuple[int, str]]:
    """Find every token in the text that RDKit accepts as a SMILES, with its position."""
    # Turn punctuation runs that never belong to a SMILES (ellipses, "...", ":::")
    # into spaces of the same length, so positions stay correct.
    masked = re.sub(r"…+|\.{2,}|:+", lambda m: " " * len(m.group()), text)
    found = []
    for match in re.finditer(r"[^\s,;?!\"'`]+", masked):
        token = match.group().rstrip(".")
        if not token or token in {"I", "A", "B"} or token.isdigit():
            continue
        if Chem.MolFromSmiles(token) is not None:
            found.append((match.start(), token))
    return found


def scan_properties(text: str) -> list[tuple[int, str]]:
    """Find property words in the text (typos allowed), with their positions."""
    tokens = [(m.start(), m.group().lower()) for m in re.finditer(r"[A-Za-z0-9]+", text)]
    used: set[int] = set()
    found = []
    for size in (4, 3, 2, 1):
        for i in range(len(tokens) - size + 1):
            span = range(i, i + size)
            if any(j in used for j in span):
                continue
            words = [tokens[j][1] for j in span]
            phrase = " ".join(words)
            key = KEYWORDS.get(phrase)
            # Fuzzy-match only real words: "I'd like" must not become "drug like".
            if key is None and all(w.isalpha() and len(w) >= 3 for w in words):
                key = fuzzy_keyword(phrase)
            if key:
                found.append((tokens[i][0], key))
                used.update(span)
    return sorted(found)


def unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def fallback_parse(prompt: str) -> dict[str, Any]:
    """Deterministic backup parser, used when Qwen's JSON is unusable."""
    props = scan_properties(prompt)
    smiles = find_smiles(prompt)
    if not smiles:
        keys = unique([k for _, k in props])
        return {"queries": [{"smiles": "", "properties": keys}] if keys else [], "out_of_scope": []}

    # A property belongs to the next SMILES after it ("MW of CCO and logP of
    # c1ccccc1"); properties after the last SMILES belong to that SMILES.
    buckets: list[list[str]] = [[] for _ in smiles]
    for pos, key in props:
        index = next((i for i, (spos, _) in enumerate(smiles) if spos > pos), len(smiles) - 1)
        buckets[index].append(key)
    # A molecule with no properties of its own shares its neighbour's
    # ("MW and logP of CCO and CCN").
    for i in range(1, len(buckets)):
        if not buckets[i]:
            buckets[i] = list(buckets[i - 1])
    for i in range(len(buckets) - 2, -1, -1):
        if not buckets[i]:
            buckets[i] = list(buckets[i + 1])

    queries = [{"smiles": s, "properties": unique(b)} for (_, s), b in zip(smiles, buckets)]
    return {"queries": merge_queries(queries), "out_of_scope": []}


def merge_queries(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for q in queries:
        entry = merged.setdefault(q["smiles"], {"smiles": q["smiles"], "properties": []})
        entry["properties"] = unique(entry["properties"] + q["properties"])
    return list(merged.values())


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Pull the JSON object out of Qwen's reply, tolerating extra text or fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip()).strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


# Qwen sometimes stretches "How many bonds?" into rotatable bonds. These
# properties are accepted only if the user's text actually names them.
REQUIRED_WORD_STARTS = {
    "rotatable_bonds": ("rot", "flex"),
    "rings": ("ring",),
    "aromatic_rings": ("aromat",),
}


def mentioned_in(prop: str, prompt: str) -> bool:
    starts = REQUIRED_WORD_STARTS.get(prop)
    if not starts or re.search(r"\b(all|every|everything)\b", prompt, re.IGNORECASE):
        return True
    return any(w.startswith(starts) for w in re.findall(r"[a-z]+", prompt.lower()))


def normalize_parse(parsed: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Check Qwen's plan against the user's actual text."""
    queries: list[dict[str, Any]] = []
    out_of_scope: list[str] = []

    for q in as_list(parsed.get("queries")):
        if not isinstance(q, dict):
            continue
        smiles = clean_smiles(q.get("smiles"))
        # Guardrail: keep only SMILES the user actually typed. Qwen sometimes
        # turns names ("aspirin") into SMILES, which would answer a question
        # the user never gave a SMILES for.
        if smiles and smiles not in prompt:
            smiles = ""
        props: list[str] = []
        for term in as_list(q.get("properties")) + as_list(q.get("other")):
            key = match_keyword(term)
            if key and not mentioned_in(key, prompt):
                out_of_scope.append("unsupported property")
            elif key:
                props.append(key)
            elif isinstance(term, str) and term.strip():
                out_of_scope.append(term.strip())
        queries.append({"smiles": smiles, "properties": unique(props)})

    for term in as_list(parsed.get("out_of_scope")):
        key = match_keyword(term)
        if key and len(queries) <= 1:
            if not queries:
                queries.append({"smiles": "", "properties": []})
            queries[0]["properties"] = unique(queries[0]["properties"] + [key])
        elif isinstance(term, str) and term.strip():
            out_of_scope.append(term.strip())

    return {"queries": merge_queries(queries), "out_of_scope": unique(out_of_scope)}


def build_plan(prompt: str, llm_text: str) -> dict[str, Any]:
    """Qwen's JSON -> checked plan, with the backup parser as a safety net."""
    parsed = extract_json_object(llm_text)
    if parsed is None:
        plan = fallback_parse(prompt)
        plan["source"] = "backup parser (Qwen JSON unreadable)"
        return plan

    plan = normalize_parse(parsed, prompt)
    plan["source"] = "qwen"

    # Qwen found no property at all, but the text clearly names one (usually a
    # bad typo): use the backup parser's reading instead.
    if not any(q["properties"] for q in plan["queries"]):
        backup = fallback_parse(prompt)
        if any(q["properties"] for q in backup["queries"]):
            backup["out_of_scope"] = [
                t for t in plan["out_of_scope"] if not match_keyword(t)
            ]
            backup["source"] = "backup parser (Qwen found no property)"
            plan = backup

    # SMILES that Qwen missed: attach them to questions that have none.
    typed = [s for _, s in find_smiles(prompt)]
    covered = {q["smiles"] for q in plan["queries"]}
    missing = [s for s in typed if s not in covered]
    if missing and not REFERS_BACK.search(prompt):
        for q in plan["queries"]:
            if not q["smiles"] and q["properties"] and missing:
                q["smiles"] = missing.pop(0)
    if not plan["queries"] and missing:
        plan["queries"] = [{"smiles": s, "properties": []} for s in missing]

    plan["queries"] = merge_queries(plan["queries"])
    return plan


# ---------------------------------------------------------------------------
# Tone matching (extra credit)
# ---------------------------------------------------------------------------
SLANG = {
    "hey", "yo", "gimme", "wanna", "gonna", "pls", "plz", "thx", "lol", "dude", "bro",
    "u", "ur", "sup", "kinda", "ya", "yeah", "btw", "lemme", "tho", "cuz", "idk", "omg",
}
FORMAL = re.compile(
    r"\b(please|kindly|could you|would you|would like|i'd like|i would|may i|thank you|"
    r"do you happen to know|grateful|appreciate)\b",
    re.IGNORECASE,
)
KNOWN_ACRONYMS = {"TPSA", "HBD", "HBA", "QED", "LOGP", "SMILES", "RDKIT", "PSA"}

TONE_STYLE = {
    "excited": ("Ooh, love it!! Here's what I crunched for you:", "Hope that helps!! Happy chemistry-ing!!"),
    "casual": ("Sure thing! Here's what I got:", "Anything else you wanna check?"),
    "formal": ("Certainly. Here are the requested values:", "Please let me know if you require anything further."),
    "neutral": ("Here are your results:", ""),
}


def detect_tone(prompt: str) -> str:
    shouted = [
        w for w in re.findall(r"\b[A-Z]{3,}\b", prompt)
        if w not in KNOWN_ACRONYMS and Chem.MolFromSmiles(w) is None
    ]
    if re.search(r"[!?]{3,}", prompt) or prompt.count("!") >= 2 or len(shouted) >= 2:
        return "excited"
    if set(re.findall(r"[a-z']+", prompt.lower())) & SLANG:
        return "casual"
    if FORMAL.search(prompt):
        return "formal"
    return "neutral"


# ---------------------------------------------------------------------------
# Building the reply                                                  [TODO 2]
# ---------------------------------------------------------------------------
def format_number(value: Any) -> str:
    if isinstance(value, float):
        text = f"{value:.2f}"
        if text in {"0.00", "-0.00"} and value != 0:
            text = f"{value:.4f}"
        return text
    return str(value)


def format_result(result: dict[str, Any]) -> list[str]:
    if not result.get("ok"):
        return [result["error"]]
    lines = [f"{result['smiles']}:"]
    for prop, value in result["properties"].items():
        label, unit = CORE_PROPERTIES[prop]
        lines.append(f"  - {label}: {format_number(value)}{unit}")
    report = result.get("drug_likeness")
    if report:
        lines.append("  - Drug-likeness (Lipinski Rule of 5 + QED):")
        for check in report["checks"]:
            status = "ok" if check["passes"] else "too high"
            lines.append(
                f"      {check['name']}: {format_number(check['value'])}{check['unit']} "
                f"(limit {check['limit']}) - {status}"
            )
        rule = "passes" if report["passes_rule_of_5"] else "fails"
        lines.append(f"      Rule of 5: {report['violations']} violation(s), {rule} (1 is allowed)")
        lines.append(f"      QED score: {report['qed']:.2f} (0 = unlike drugs, 1 = very drug-like)")
        lines.append(f"      Verdict: {report['verdict']}")
    return lines


def is_follow_up_for(prompt: str, smiles: str) -> bool:
    """True for "How about for CCO?" or a prompt that is just the SMILES."""
    leftover = normalize_text(prompt.replace(smiles, " "))
    return bool(FOLLOW_UP.search(prompt)) or not leftover


async def answer(prompt: str, plan: dict[str, Any], tools: Any) -> str:
    """Resolve follow-ups from memory, call the RDKit tools, and write the reply."""
    jobs: list[tuple[str, list[str]]] = []
    missing_smiles = False
    smiles_without_question: list[str] = []

    for q in plan["queries"]:
        smiles, props = q["smiles"], list(q["properties"])
        if props and not smiles:
            if SESSION_STATE["last_smiles"] and (REFERS_BACK.search(prompt) or FOLLOW_UP.search(prompt)):
                smiles = SESSION_STATE["last_smiles"]
            else:
                missing_smiles = True
                continue
        if smiles and not props:
            if SESSION_STATE["last_properties"] and is_follow_up_for(prompt, smiles):
                props = list(SESSION_STATE["last_properties"])
            else:
                smiles_without_question.append(smiles)
                continue
        jobs.append((smiles, props))

    if not jobs:
        if missing_smiles:
            return NEED_SMILES_MESSAGE
        if smiles_without_question and not plan["out_of_scope"]:
            return f"What would you like to know about {', '.join(smiles_without_question)}? {SCOPE_MESSAGE}"
        return SCOPE_MESSAGE

    results = [await run_query(tools, smiles, props) for smiles, props in jobs]

    good = [(r, props) for r, (_, props) in zip(results, jobs) if r.get("ok")]
    if good:
        SESSION_STATE["last_smiles"] = good[-1][0]["smiles"]
        SESSION_STATE["last_properties"] = unique([p for _, props in good for p in props])

    body: list[str] = []
    for result in results:
        body.extend(format_result(result))

    notes = []
    if missing_smiles:
        notes.append(f"One of your questions didn't include a SMILES string. {NEED_SMILES_MESSAGE}")
    if plan["out_of_scope"]:
        notes.append(f"I can't help with: {', '.join(plan['out_of_scope'])}. {SCOPE_MESSAGE}")

    if good:
        opener, closer = TONE_STYLE[detect_tone(prompt)]
        parts = [opener, "\n".join(body)] + notes + ([closer] if closer else [])
    else:
        parts = ["\n".join(body)] + notes
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Qwen
# ---------------------------------------------------------------------------
def load_qwen() -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Pick the best available hardware: Apple GPU, NVIDIA GPU, or CPU.
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    # float16 on GPUs; float32 on CPU, where half precision is slow or unsupported.
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    return tokenizer, model, device


def ask_qwen(prompt: str, tokenizer: Any, model: Any, device: str) -> str:
    """Send the system prompt + user text to Qwen and return its raw reply."""
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=384,
            do_sample=False,  # greedy decoding: the same text always gives the same plan
            temperature=None,  # unset Qwen's sampling defaults so transformers doesn't warn
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------
async def chat_loop(tokenizer: Any, model: Any, device: str, use_mcp: bool, debug: bool) -> None:
    async with open_tools(use_mcp) as tools:
        print(f"Loaded {MODEL_ID} on {device}. RDKit tools: {tools.label}.")
        print("Ask about a SMILES string. Type 'help' for examples or 'quit' to exit.")
        while True:
            try:
                prompt = input("\nPrompt (type 'quit' to exit): ").strip()
            except EOFError:
                break
            if prompt.lower() in {"quit", "exit"}:
                break
            if not prompt:
                continue
            if prompt.lower() in {"help", "?"}:
                print(HELP_MESSAGE)
                continue

            llm_text = ask_qwen(prompt, tokenizer, model, device)
            plan = build_plan(prompt, llm_text)
            if debug:
                print(f"[debug] Qwen output: {llm_text.strip()}")
                print(f"[debug] Plan: {json.dumps(plan)}")
            print(await answer(prompt, plan, tools))


def main() -> None:
    parser = argparse.ArgumentParser(description="Homework 2 chemical Q&A agent")
    parser.add_argument("--rdkit-mcp-server", action="store_true", help="internal: run the RDKit MCP server")
    parser.add_argument("--no-mcp", action="store_true", help="call RDKit directly instead of through MCP")
    parser.add_argument("--debug", action="store_true", help="print Qwen's raw output and the checked plan")
    args = parser.parse_args()

    if args.rdkit_mcp_server:
        run_mcp_server()
        return

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tokenizer, model, device = load_qwen()
    try:
        asyncio.run(chat_loop(tokenizer, model, device, use_mcp=not args.no_mcp, debug=args.debug))
    except KeyboardInterrupt:
        pass
    print("\nBye!")


if __name__ == "__main__":
    main()
