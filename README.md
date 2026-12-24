# Thinking through Drawing: Architectural Chain of Thought (CoSR)

Code and processed evaluation datasets for:

> **Thinking through drawing: Architectural chain of thought for spatial reasoning in vision-language models**  
> Deli Liu, Xiaoping Zhou\*, and Yu Li  
> Beijing University of Civil Engineering and Architecture, Beijing, China  
> \*Lead contact / Correspondence: `zhouxiaoping@bucea.edu.cn`

## Repository Structure

```text
.
├── src/
│   ├── config.py                            # Global paths, fonts, and palette
│   ├── ifc_loader.py                        # Read-only IfcOpenShell geometry parser (IfcSpace excluded)
│   ├── void_engine.py                       # Deterministic voxel spatial inversion (seed=42)
│   ├── renderer.py                          # Plan, Section, Axonometric, Pure Void, Labeled Void renderers
│   ├── ollama_client.py                     # Local Ollama inference client (temperature=0.0)
│   ├── cosr_agent.py                        # Multi-turn JSON tool-calling CoSR agent
│   ├── run_debiased_benchmark.py            # Diagnostic blind text-only & counterfactual audits
│   ├── run_honest_decomposition.py          # Static single-turn polarity-collapse audit
│   ├── run_5bldg_extension.py               # 5-building multi-turn CoSR benchmark (n=24)
│   ├── run_n48_power_expansion.py           # F1+F2 power expansion (n=48, view_only vs. cosr_labeled)
│   ├── run_faithfulness_ablation.py         # Step-0 visual evidence faithfulness ablation (n=24)
│   ├── run_color_interference_experiment.py # 6-group controlled color-interference study (216 calls)
│   ├── run_thinking_through_drawing.py      # Initial L1–L4 compositional & intervention benchmark (n=16)
│   ├── run_ttd_expanded.py                  # Expanded L1–L4 benchmark (n=48) + naive color-matcher
│   ├── run_adaptive_ear.py                  # Adaptive CoSR vs. Random/Fixed/Oracle EAR study (n=24)
│   ├── make_unified_fig1.py                 # Figure 1 script
│   ├── merge_fig2_fig3.py                   # Figure 2 layout script
│   ├── generate_patterns_figures.py         # Figures 3–5 scripts
│   ├── make_fig7_ttd.py                     # Figure 6 script (L1–L4 + interventions, n=48)
│   └── make_fig7_adaptive_ear.py            # Figure 7 script (Adaptive EAR + dissociation)
├── outputs/                                 # Processed JSON traces and summary statistics
│   ├── *.json                               # Main, F1+F2, faithfulness, color-interference results
│   ├── cosr_traces/**/trace.json            # Full multi-turn trajectory JSON logs
│   ├── ttd_experiments/*.json               # Compositional L1–L4 & naive color-matcher results
│   └── adaptive_ear/*.json                  # Adaptive CoSR EAR results (gemma3:12b, qwen2.5vl:32b)
├── requirements.txt
└── README.md
```

## Raw BIM Datasets

All experiments use five publicly available IFC2X3 / IFC4 building models (zero `IfcSpace` labels used):
1. `AC20-FZK-Haus.ifc` (buildingSMART / KIT)
2. `Duplex_A_20110907.ifc` (buildingSMART)
3. `AC20-Institute-Var-2.ifc` (buildingSMART / KIT)
4. `Office Building Architectural.ifc` (IBPSA Project 1 WP2.2)
5. `AC-20-Smiley-West-10-Bldg.ifc` (IBPSA Project 1 WP2.2)

Update `IFC_ROOT` in `src/config.py` (and `OFFICE_IFC` / `SMILEY_IFC` paths if stored separately) to point to your local copies.

## Reproduction

```bash
pip install -r requirements.txt

ollama pull gemma3:4b
ollama pull gemma3:12b
ollama pull qwen2.5vl:7b
ollama pull qwen2.5vl:32b

python src/run_adaptive_ear.py --models gemma3:12b qwen2.5vl:32b
python src/run_ttd_expanded.py --verify-only
python src/run_ttd_expanded.py --models gemma3:12b qwen2.5vl:32b
```

## Hardware & License

All inferences ran locally via Ollama (`temperature = 0.0`, `Q4_K_M` quantization) on a single AMD Strix Halo workstation (32 threads, 61 GiB unified memory). Code and processed data are released under the MIT License.
