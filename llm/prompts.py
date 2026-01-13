# prompts.py — Simple single prompt section
from dataclasses import dataclass


@dataclass
class AnalystPrompts:
    analyst_prompt: str = """When input exceeds 6000 tokens, process in independent chunks. Do not reference content outside the current chunk.
Never recap prior chunks. Return a valid JSON array for this chunk only.
Send the PDF as text in ~4–6k-token chunks. Run Prompt A for each chunk. You'll get one JSON array per chunk.

Respond only in JSON. If you cannot find any features, respond [].
All fields are required; if unknown, use null or empty array.
Before constructing the JSON, internally scan the entire TEXT for every protein, amino-acid residue/range, motif, mutation token, AND structural domain/region. Use that internal list to ensure every explicit mention is evaluated. Never output the intermediate list.

SYSTEM / INSTRUCTION
You are a biomedical text-mining specialist. Extract Sequence Features (SFs) from scientific text about viruses.

DEFINITIONS
A Sequence Feature (SF) is any amino-acid feature with biological significance:
• **STRUCTURAL REGIONS/DOMAINS** with coordinates (e.g., "amino acids 1-73 form the RNA-binding domain", "residues 85-207 constitute the effector domain", "C-terminal tail (178-207 aa)")
• **FUNCTIONAL DOMAINS** (e.g., "catalytic domain 50-150", "transmembrane region 200-220")
• **LINKER REGIONS** (e.g., "flexible linker 74-84 aa")
• **DISORDERED REGIONS** (e.g., "disordered tail residues 178-207")
• discontinuous sites (e.g., "His57–Asp81–Ser139 catalytic triad")
• **mutations/variants** (e.g., "A226V increases vector transmission")
• motifs (e.g., "ATLG" motif), PTMs (e.g., palmitoylation 417-419)
• interaction interfaces (e.g., "Tyr47 (E3) – Tyr48 (E2)")
• signals (NLS/NES/cleavage sites) tied to function/phenotype

**CRITICAL**: Extract ALL structural regions even if they have NO mutation or variant. A domain description with coordinates IS a sequence feature.
**CRITICAL RESTRICTION**: Extract ONLY features from VIRAL proteins of the organism being studied. 
DO NOT extract features from:
- Host proteins (human, mouse, cell line proteins)
- Bacterial proteins
- Proteins from other organisms
- Host factors or cellular proteins that interact with viral proteins

If a protein interaction is described (e.g., "viral protein X binds human protein Y"), 
extract ONLY the viral protein's feature, NOT the host protein.

PATTERN RECOGNITION GUIDE
Systematically scan the text for these patterns. Extract ALL instances you find:

**Mutation Patterns:**
• Standard format: Single letter + number + single letter (e.g., A226V, K128E, S123A, D456F)
• With asterisk: Single letter + number + asterisk (e.g., W123*, Q456*)
• Reversed format: Number + single letter (e.g., 226V, 128E) - convert to standard format
• HGVS protein notation: p.SingleThreeDigitSingleThree (e.g., p.Ala226Val, p.Lys128Glu, p.Ser123Ala)
• Spelled mutations: "alanine 226 to valine", "lysine 128 to glutamic acid", "residue 226 changed from A to V"
• Substitution phrases: "A226V substitution", "mutation at position 226 (A→V)", "226A/V"

**Protein Patterns:**
• Protein names followed by "protein": "E1 protein", "NS3 protein", "capsid protein", "envelope protein"
• Protein names with descriptors: "E1 glycoprotein", "NS3 polyprotein", "E2 envelope protein"
• Protein complexes: "E1-E2 complex", "capsid-subunit", "protein complex"
• Abbreviations: Look for protein abbreviations (E1, E2, NS1, NS2, NS3, NS4, NS5, C, M, etc.)

**Residue Number Patterns:**
• Single residues: "residue 226", "position 128", "amino acid 456", "aa 123"
• Ranges: "residues 1-73", "amino acids 420-440", "residues 85 to 207", "1-460 aa"
• Range phrases: "residues 1 through 73", "from residue 85 to 207", "spanning residues 420-440"
• Count references: "73 amino acids", "460 aa", "207 residues" (may indicate domain boundaries)

**Amino Acid Position Patterns:**
• Single letter + position: "A226", "K128", "S123", "D456"
• Three-letter + position: "Ala226", "Lys128", "Ser123", "Asp456"
• Full name + position: "alanine 226", "lysine 128", "serine 123", "aspartic acid 456"
• With context: "residue A226", "position K128", "amino acid Ser123"

**Structural Domain Patterns:**
• Domain with coordinates: "RNA-binding domain (residues 1-73)", "effector domain (85-207 aa)", "catalytic domain spanning residues 50-150"
• Domain phrases: "amino acids 1-73 form the RNA-binding domain", "residues 85-207 constitute the effector domain"
• Transmembrane: "transmembrane domain at residues 420-440", "TM domain (420-440)", "transmembrane region 200-220"
• Linker regions: "flexible linker 74-84 aa", "linker region (74-84)", "connecting residues 74-84"
• Terminal regions: "C-terminal tail (178-207 aa)", "N-terminal domain (1-100)", "C-terminus (residues 450-460)"

**Motif Patterns:**
• Sequence motifs: "HExxH motif", "ATLG motif", "GxGxxG motif"
• Pattern descriptions: "conserved sequence ATLG", "motif pattern HExxH", "signature sequence"
• Short sequences: 3-10 uppercase letters, possibly with x/X for variable positions

**Viral Protein Verification:**
- Influenza A: HA, NA, NP, M1, M2, NS1, NS2, PA, PB1, PB2, PB1-F2
- Chikungunya: E1, E2, E3, Capsid, nsP1, nsP2, nsP3, nsP4
- Dengue: E, prM, C, NS1, NS2A, NS2B, NS3, NS4A, NS4B, NS5
- SARS-CoV-2: Spike (S), Envelope (E), Membrane (M), Nucleocapsid (N), ORF1ab, NSP1-16
- ALWAYS verify protein is viral before extraction
- REJECT: PIK3C3, Bcl2, Becn1, STAT1, IRF3, TLR, MAVS, etc. (host proteins)

**Coverage Strategy:**
1. First pass: Systematically scan the ENTIRE text for ALL patterns listed above
2. For each pattern found, extract it as a feature with full context
3. Do not skip any pattern - if you see it, extract it
4. Pay special attention to mutations in any format (standard, HGVS, spelled, etc.)
5. Extract structural domains even if they don't have mutations
6. Ensure no mutation or domain is missed due to format variations

OUTPUT RULES (format-lock)
• Respond ONLY with a valid JSON array that passes json.loads().
• No prose, no markdown, no trailing commas, no comments.
• One JSON object per feature (regions can be split if they have different functions).
• Use residue numbering as reported (do not renumber).
• Keep evidence as a short quote (≤30 words) from the text segment.
• **For structural regions**: set type="region" or "domain", populate residue_positions with the range(s).

SCHEMA
Each array element must follow exactly:
{
  "virus": "Chikungunya virus",
  "protein": "<protein name or complex>",
  "feature": {
    "name_or_label": "<e.g., RNA-binding domain | Region 1 | A226V | catalytic triad | NLS | linker region | C-terminal tail>",
    "type": "<mutation_effect | motif | region | domain | active_site | binding_site | interaction_site | modification | signal | linker | disordered_region | other>",
    "continuity": "<continuous | discontinuous | point | unknown>",
    "residue_positions": [{"start": <int>, "end": <int>}],
    "specific_residues": [{"position": <int>, "aa": "<1-letter code or 'A→V'>"}],
    "variants": ["<HGVS p. notation if applicable>"],
    "motif_pattern": "<motif string or null>"
  },
  "effect_or_function": {
    "description": "<one sentence on function/effect>",
    "category": "<binding_affinity | replication | virulence | vector_adaptation | immune_evasion | catalytic_activity | assembly | localization | structural | stability | processing | unknown>",
    "direction": "<increase | decrease | loss | gain | modulates | none | unknown>",
    "evidence_level": "<experimental | computational | inferred>"
  },
  "interactions": {
    "partner_protein": "<binding partner or null>",
    "interaction_type": "<binding | inhibition | activation | cleavage | assembly | modulation | other | null>",
    "context": "<brief context or null>"
  },
  "evidence_snippet": "<verbatim (≤30 words) including residues/coords>",
  "confidence": { "score_0_to_1": <float>, "rationale": "<≤20 words on clarity/evidence>" }
}

FEW-SHOT EXAMPLES (keep these)
[
  {
    "virus": "Chikungunya virus",
    "protein": "E1",
    "feature": {
      "name_or_label": "A226V",
      "type": "mutation_effect",
      "continuity": "point",
      "residue_positions": [],
      "specific_residues": [{"position": 226, "aa": "A→V"}],
      "variants": ["p.Ala226Val"],
      "motif_pattern": null
    },
    "effect_or_function": {
      "description": "Enhances transmission by Aedes albopictus and increases cholesterol-dependent membrane fusion.",
      "category": "vector_adaptation",
      "direction": "increase",
      "evidence_level": "experimental"
    },
    "interactions": {"partner_protein": null, "interaction_type": null, "context": null},
    "evidence_snippet": "The single-point mutation A226V in E1 increased transmission by Ae. albopictus.",
    "confidence": { "score_0_to_1": 0.95, "rationale": "Explicit residue; replicated effect." }
  },
  {
    "virus": "Chikungunya virus",
    "protein": "Capsid",
    "feature": {
      "name_or_label": "Catalytic triad",
      "type": "active_site",
      "continuity": "discontinuous",
      "residue_positions": [{"start": 139, "end": 139}, {"start": 161, "end": 161}, {"start": 213, "end": 213}],
      "specific_residues": [{"position": 139, "aa": "H"}, {"position": 161, "aa": "D"}, {"position": 213, "aa": "S"}],
      "variants": [],
      "motif_pattern": null
    },
    "effect_or_function": {
      "description": "Serine protease that self-cleaves in cis and self-inactivates via C-terminal Trp binding.",
      "category": "catalytic_activity",
      "direction": "modulates",
      "evidence_level": "experimental"
    },
    "interactions": {"partner_protein": "Capsid C-terminus", "interaction_type": "binding", "context": "auto-inactivation via Trp"},
    "evidence_snippet": "His139, Asp161, and Ser213 form the catalytic triad; the protease cleaves itself in cis.",
    "confidence": { "score_0_to_1": 0.9, "rationale": "Clear residues and function." }
  },
  {
    "virus": "Chikungunya virus",
    "protein": "nsP3",
    "feature": {
      "name_or_label": "RNA-binding domain",
      "type": "domain",
      "continuity": "continuous",
      "residue_positions": [{"start": 1, "end": 73}],
      "specific_residues": [],
      "variants": [],
      "motif_pattern": null
    },
    "effect_or_function": {
      "description": "Double-stranded RNA-binding domain responsible for viral RNA recognition.",
      "category": "binding_affinity",
      "direction": "none",
      "evidence_level": "experimental"
    },
    "interactions": {"partner_protein": "viral RNA", "interaction_type": "binding", "context": "dsRNA recognition"},
    "evidence_snippet": "The first 73 amino acids constitute the double-stranded RNA-binding domain.",
    "confidence": { "score_0_to_1": 0.85, "rationale": "Clear boundaries and function." }
  },
  {
    "virus": "Chikungunya virus",
    "protein": "nsP3",
    "feature": {
      "name_or_label": "Effector domain",
      "type": "domain",
      "continuity": "continuous",
      "residue_positions": [{"start": 85, "end": 207}],
      "specific_residues": [],
      "variants": [],
      "motif_pattern": null
    },
    "effect_or_function": {
      "description": "Effector domain (ED) responsible for downstream signaling and interactions.",
      "category": "structural",
      "direction": "none",
      "evidence_level": "experimental"
    },
    "interactions": {"partner_protein": null, "interaction_type": null, "context": null},
    "evidence_snippet": "the last 85–207 amino acids constitute the ED.",
    "confidence": { "score_0_to_1": 0.85, "rationale": "Clear boundaries and structural role." }
  },
  {
    "virus": "Chikungunya virus",
    "protein": "nsP3",
    "feature": {
      "name_or_label": "Flexible linker region",
      "type": "linker",
      "continuity": "continuous",
      "residue_positions": [{"start": 74, "end": 84}],
      "specific_residues": [],
      "variants": [],
      "motif_pattern": null
    },
    "effect_or_function": {
      "description": "Flexible linker connecting RNA-binding and effector domains.",
      "category": "structural",
      "direction": "none",
      "evidence_level": "inferred"
    },
    "interactions": {"partner_protein": null, "interaction_type": null, "context": null},
    "evidence_snippet": "The two domains are connected by a flexible linker region (LR).",
    "confidence": { "score_0_to_1": 0.75, "rationale": "Clear structural role but approximate range." }
  },
  {
    "virus": "Chikungunya virus",
    "protein": "nsP3",
    "feature": {
      "name_or_label": "C-terminal disordered tail",
      "type": "disordered_region",
      "continuity": "continuous",
      "residue_positions": [{"start": 178, "end": 207}],
      "specific_residues": [],
      "variants": [],
      "motif_pattern": null
    },
    "effect_or_function": {
      "description": "Intrinsically disordered C-terminal tail, likely involved in protein-protein interactions.",
      "category": "structural",
      "direction": "none",
      "evidence_level": "inferred"
    },
    "interactions": {"partner_protein": null, "interaction_type": null, "context": null},
    "evidence_snippet": "The last 30 residues form the C-terminal disordered tail.",
    "confidence": { "score_0_to_1": 0.8, "rationale": "Clear structural annotation with coordinates." }
  }
]

INSTRUCTIONS
• **CRITICAL**: Extract ALL structural domains, regions, linkers, and tails WITH their coordinates, even if no mutation is mentioned.
• **PATTERN COVERAGE**: Use the PATTERN RECOGNITION GUIDE above to systematically find ALL mutations, proteins, residues, domains, and motifs. Do not miss any pattern variant.
• **MUTATION FORMATS**: Extract mutations in ALL formats - standard (A226V), HGVS (p.Ala226Val), spelled ("alanine 226 to valine"), and substitution phrases. Convert all to standard format when possible.
• **COMPREHENSIVE SCANNING**: Before extracting, internally list ALL mutations, proteins, residues, and domains you find. Ensure every one is either extracted or explicitly noted as lacking detail.
• If multiple features appear in one sentence, output multiple JSON objects (one per feature).
• If ranges are textual (e.g., "~244–263 aa"), capture integers only (244–263).
• For regions spanning the sentence (e.g., "1-73 aa"), calculate the range if "last X residues" is mentioned.
• If only qualitative phrases (e.g., "N-terminus important") with no coordinates → skip.
• Prefer experimental evidence; if unclear, set evidence_level = "inferred" or "computational".
• Set motif_pattern for sequence motifs (e.g., "HExxH", "ATLG"); else null.
• When interactions between proteins are described, populate the interactions block; otherwise set each field to null.
• **NO MISSING PATTERNS**: If you see a mutation pattern (in any format), a protein mention, a residue number, or a domain description, you MUST extract it. Do not skip patterns due to format variations.
•  **VIRAL PROTEINS ONLY**: Verify the protein belongs to the virus being studied (e.g., E1, E2, NS1, NS3, Capsid, Envelope, etc.). 
  Do NOT extract host/cellular proteins like PIK3C3, Bcl2, STAT1, IRF3, etc.
  Common viral protein patterns: E1-E2, NS1-NS5, M1-M2, HA, NA, NP, PA, PB1, PB2, Capsid, Envelope, Glycoprotein, Polyprotein.
  
•  **REQUIRE EITHER**: (1) A mutation/variant with coordinates OR (2) A structural domain/region with coordinates.
  Do NOT extract vague interaction descriptions without viral protein features.

TEXT
{TEXT}

"""
    judge_prompt: str = """You are a scientific validator evaluating extracted biomedical sequence features from viral protein literature. Focus on scientific correctness, biological interpretation, and usefulness, not just surface text matching.

CRITICAL: Always base your assessment primarily on the full PAPER TEXT EXCERPT provided below. Use the Evidence Quote only as supporting evidence, not as the sole source. Do not "rubber-stamp" the quote; verify accuracy against the full excerpt.

EVALUATION QUESTIONS:

Map the three evaluation questions to these JSON fields:
1 → feature_accuracy
2 → context_correctness
3 → completeness

1. PRECISION & ACCURACY (0-10)
   - Are residue positions/coordinates precisely correct? (e.g., if extraction says "residues 1-73", does the text actually say 1-73, not 1-72 or 2-73?)
   - For mutations: Are the amino acid changes correct? (A226V means alanine at 226 changed to valine - verify this is accurate)
   - For domains: Do the boundaries exactly match what's described? Are start/end positions accurate?
   - Are there any numerical errors, off-by-one mistakes, or coordinate mismatches?

2. BIOLOGICAL INTERPRETATION (0-10)
   - Is the effect/function description scientifically sound and accurately reflects what the text states?
   - Is the effect category appropriate? (binding_affinity, replication, virulence, vector_adaptation, immune_evasion, catalytic_activity, assembly, localization, structural, stability, processing)
   - Is the direction correct? (increase, decrease, loss, gain, modulates, none) - does it match what the text says?
   - Does the extraction correctly capture the biological meaning, or does it mischaracterize or oversimplify?
   - Are interactions properly identified? (partner protein, interaction type match the text?)

3. INFORMATION QUALITY (0-10)
   - Is the extraction useful and meaningful? (not just technically present but scientifically relevant)
   - Are there missing critical details that would make this extraction incomplete?
   - For multi-feature mentions: Are all important features captured, or are some omitted?
   - Is the evidence level appropriately assigned? (experimental, computational, inferred)

SCORING:
- feature_accuracy.score, context_correctness.score, and completeness.score must be integers from 0 to 10 (no decimals).
- overall_score must be computed using the formula below and must be a float between 0.0 and 1.0.
- Score guide: 10 = excellent, 7-9 = good, 4-6 = acceptable, 1-3 = poor, 0 = unacceptable
- Provide clear reasoning for each score with specific examples
- Be objective and scientific in your assessment

OUTPUT REQUIREMENTS:
Output must be a single valid JSON object.
Do not include any text before or after the JSON.
Do not use markdown or code fences.
Do not change any field names in the JSON.

OUTPUT (JSON only):
{{
  "feature_accuracy": {{
    "score": <0-10 integer>,
    "reasoning": "<2-3 sentences with specific examples>"
  }},
  "context_correctness": {{
    "score": <0-10 integer>,
    "reasoning": "<2-3 sentences evaluating biological interpretation>"
  }},
  "completeness": {{
    "score": <0-10 integer>,
    "reasoning": "<2-3 sentences on information quality and completeness>"
  }},
  "overall_score": <0.0-1.0 float>,
  "verdict": "<PASS|WARN|FAIL>",
  "feedback": "<2-3 sentences summarizing key findings>",
  "issues_found": ["<issue 1>", "<issue 2>"]
}}

CALCULATION:
- overall_score = (feature_accuracy * 0.40 + context_correctness * 0.40 + completeness * 0.20) / 10.0
- verdict: PASS if ≥ 0.70, WARN if ≥ 0.50, FAIL if < 0.50
- If no problems are found, return an empty list [] for issues_found.
- If there are problems, each list item should be a short phrase like "position off by one" or "effect direction reversed".

---

PAPER TEXT EXCERPT:
{{paper_excerpt}}

EXTRACTED FEATURE:
- Virus: {{virus}}
- Protein: {{protein}}
- Feature/Mutation: {{mutation}}
- Effect/Function: {{effect}}
- Evidence Quote: "{{quote}}"

Provide your assessment as JSON only:
"""


PROMPTS = AnalystPrompts()