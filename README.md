# Pitch Screener: an AI agent that fact-checks biotech pitch decks

**For:** analysts at Edge Venture Capital, a (fictional) seed–Series A life-sciences fund.
**What it does:** turns a pitch-deck PDF into a first-pass screening memo. It checks trial, enrolment, efficacy and competitor claims against ClinicalTrials.gov and PubMed, labels each one **verified**, **contradicted** or **unverified** with its source, reads the whole deck for internal contradictions, and scores fit against the fund thesis. The agent triages; the analyst decides.

MIT 15.071 The AI Edge · Project 2 · Felix Humphries, Abby Wu, Maria Imbett, Afis Ajala

**Slides:** [full deck (PDF)](slides/edge_venture_capital.pdf) · [2-minute video deck (PDF)](slides/edge_venture_capital_4slide.pdf); PowerPoint files are in `slides/`.

## How it works

```
deck.pdf ─► 1. Slide reader ─► 2. Claim selector ─► 3. Verifier ────────────► 5. Memo writer ─► memo.md, memo PDF,
            Claude vision,      ranks claims by       prefetch lookups in code,  thesis + template    summary.json
            claims as JSON      checkability, caps    then Claude judges each       ▲
                                (MAX_VERIFY, ≤3/slide) claim (≤2 extra lookups)     │
                                                          │                         │
            4. Whole-deck review: Claude reads the slides together (no tools) and flags
               internal contradictions, arithmetic and implausible claims ───────────┘
                         get_trial · search_trials · find_competitors · search_pubmed
                         (ClinicalTrials.gov API v2, NCBI E-utilities)
```

- **No verdict without evidence (guardrail in code).** A verdict given before any lookup is sent back; "verified" or "contradicted" with no successful lookup is downgraded to "unverified"; failed lookups never count as evidence.
- **Accuracy rules in the verifier prompt:** compare like with like (same endpoint, population, timepoint); estimated enrolment is never a contradiction; known drug aliases (e.g. CAN-2409 = aglatimagene).
- **Two complementary checks.** The verifier catches facts that disagree with the outside world (fake NCT IDs, wrong phase, inflated enrolment). The whole-deck review catches numbers that disagree with each other. Its flags appear in the memo as "[Deck consistency]" and never change a claim label.
- **Not checked by tools:** patents, team, cash and market size (no lookup tool yet).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # set NCBI_EMAIL; choose the backend
python -m src.tools NCT04495153   # checks ClinicalTrials.gov and PubMed are reachable
claude -p "Say OK"                # checks Claude Code is signed in (default backend)
pytest                            # ~125 offline unit tests (no network, no Claude calls)
```

**Model access.** `LLM_BACKEND=claude_code` (default) runs model calls through Claude Code (`claude -p`) with your own Claude account, so no API key is needed; tool use is emulated with schema-validated JSON. `LLM_BACKEND=api` uses the Anthropic API with `ANTHROPIC_API_KEY`. Use the main model (Sonnet) for slide reading: in our test, Haiku misread drug names on an image-based deck and caught 0/10 planted errors vs 3/10 with Sonnet.

## Usage

```bash
python -m src.agent data/decks/original/09_candel.pdf     # one deck
python -m src.agent data/decks/altered --skip-existing    # a folder; skips finished decks
python -m src.agent <deck.pdf> --reread                   # fresh run, ignoring saved work
python -m src.agent <deck.pdf> --rememo                   # reuse claims + verdicts, rewrite the memo only
python server.py                                          # web app at http://localhost:8501
python -m eval.baseline data/decks/altered                # no-tools baseline (whole-deck read only)
```

Outputs: `outputs/run1/<deck>/claims.json, verdicts.json, deck_flags.json, memo.md, <deck>_screening_memo.pdf, summary.json`. Work is saved as it goes (`slide_cache/`, `verdict_cache/`), so a crash or usage limit costs nothing on the rerun. Settings: `MAX_VERIFY` (claims checked per deck), `WORKERS`, `DECK_REVIEW=0` to switch off the whole-deck review.

## Evaluation

**Method.** We planted 47 subtle, realistic errors in 5 real company decks (Compass, Inspirna, PDS Biotech, Candel, EMC2 Bio): fabricated NCT IDs, upgraded phases, inflated enrolment, more favourable efficacy and hazard ratios, stronger patent, cash and market claims. Planting uses `eval/alter_deck.py` (text layer) or `eval/replant_image_deck.py` (image-based decks). The answer key is kept out of the public repo. Each planted error was scored by hand as caught or missed.

| Planted errors caught | Agent (tools) | Whole-deck read (no tools) | Either check (v10) |
|---|---|---|---|
| Trial ID, phase and status | **10/10 (100%)** | 3/10 | 10/10 |
| Enrolment and patients dosed | 2/5 (40%) | 1/5 | 3/5 |
| *All registry-checkable* | ***12/15 (80%)*** | *4/15 (27%)* | *13/15 (87%)* |
| Published results (efficacy, benchmarks) | 4/15 (27%) | 6/15 (40%) | 7/15 (47%) |
| No lookup tool (IP, cash, market, team) | 0/17 (0%) | 5/17 (29%) | 5/17 (29%) |
| **Total** | **16/47 (34%)** | **15/47 (32%)** | **25/47 (53%)** |

- **Exact registry facts are reliable:** the agent caught every planted fake trial ID (4), wrong phase (5) and wrong status (1). Its registry misses were all enrolment figures, which need judgement (estimated vs actual). Two of the fake IDs were flagged even though the agent misread the ID, and 10 cases is a small sample.
- **Tools beat a plain read:** Claude reading the deck alone caught 15/47 but raised 107 flags across the 5 altered decks to find them. The two checks catch different errors (6 caught by both), so v10 runs both.
- **False flags:** 0 "contradicted" verdicts across 22 claims checked on a fully accurate 10-slide evidence deck (21 of the 22 came back "unverified").
- **Time and cost:** about 13–38 minutes per deck; $2.65–6.83 per deck at API prices ($0 extra on a Claude subscription).
- **Caveat:** each error was planted in one place, which often made the deck contradict itself. That makes errors easier for the whole-deck read than a consistent real-world misrepresentation would be.

## Repo layout

```
context/  fund_thesis.md, memo_template.md
src/      agent.py (pipeline), slide_reader.py, verifier.py, tools.py, deck_review.py, memo_writer.py,
          report_pdf.py, llm.py (Claude Code / API backends), env.py
eval/     alter_deck.py, replant_image_deck.py, baseline.py, score.py
tests/    offline unit tests (fake Claude, fake registry)
web/      index.html (served by server.py)
docs/     architecture diagram, deck sources
slides/   presentation decks (.pptx and .pdf)
```

## Limitations and next steps

Misses claims that exist only in charts or low-resolution images; cannot verify conference-only data that is not in PubMed; cannot check patents, financials or team. Next: add patent (USPTO/Google Patents) and SEC-filing tools, a few worked claim-check examples in the prompts, and a cross-deck memory of red flags; keep the planted-error set as a regression test. Use only public or non-confidential decks, and run on a firm-approved Claude account.
