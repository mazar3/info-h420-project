# Study notes — Section 2: Sustainability

These notes prepare you for the oral presentation of Section 2 and the questions that follow. They start with the basics. The code is in [`notebooks/2_sustainability.ipynb`](../notebooks/2_sustainability.ipynb), alongside the Impact Framework manifest [`notebooks/2_carbon_aware.yml`](../notebooks/2_carbon_aware.yml), its output [`notebooks/2_carbon_aware_output.yaml`](../notebooks/2_carbon_aware_output.yaml), and the electricity grid data [`notebooks/2_grid_intensity_2025-05-15.csv`](../notebooks/2_grid_intensity_2025-05-15.csv). See Chapter 2 of the report.

## 1. What the assignment asks for

We need to assess the environmental impact of **the classifier**, defined in `common.py`, using the standards and tools of the **Green Software Foundation (GSF)**.

1. Measure the energy **E** consumed with the **Impact Framework** or a lightweight Python tool. We use **CodeCarbon**.
2. Calculate two **SCI** scores, one for training (**Provider boundary**) and one for inference on the test set (**Consumer boundary**), averaging over **100 loops**.
3. Choose the functional units **R** (for example, 1 training run and 1,000 predictions) and document the assumptions about **I** and **M**.
4. Simulate shifting training in time and/or location (**carbon-aware simulation**) with the **Carbon Aware SDK** or **Impact Framework** manifests, then discuss the **trade-offs**.

## 2. The basics

### Carbon, energy, and power

- **CO2e** (**CO2 equivalent**) expresses different greenhouse gases in terms of how much CO2 would cause the same warming, so we can add them up. For example, methane has about 28 times the warming impact of CO2 over 100 years. In the course, we often just say “carbon.”
- **Power**, measured in watts (W), is the rate at which energy is used. 1 W = 1 joule per second.
- **Energy**, measured in kWh, is power × time. 1 kWh = 1,000 W for one hour = 3.6 million joules. Our values are small, so we display them in **mWh**. 1 kWh = 1,000 Wh = 1,000,000 mWh. **Watch the units.** Missing the factor of 1,000 between kWh and Wh is a common mistake. In the notebook, $E$ stays in kWh for the calculations. We convert values only for display (× 10^6 for mWh and × 1,000 to go from g to mg).

### Grid carbon intensity (I)

The CO2e emitted to generate 1 kWh of electricity depends on which power plants are running. Coal emits about 820 to 1,000 g/kWh, gas about 490, and nuclear, wind, and solar a few dozen. **I**, measured in **gCO2e/kWh**, is the weighted average of the electricity mix. It varies in two ways.

- **By location.** France (nuclear) and Sweden (hydropower and nuclear) are at about 20 to 40 g/kWh, while Poland (coal) is at about 500 to 600 g/kWh.
- **Over time.** On a sunny day, solar power lowers $I$ in the afternoon. A grid with a lot of wind power can be cleaner at night.

We use **location-based** intensity, which reflects the physical grid supplying the electricity. The calculation excludes green certificates and offsets.

### Operational and embodied emissions

- **Operational emissions** ($O = E \cdot I$) come from the electricity used while the software runs.
- **Embodied carbon**, also called **embedded carbon**, comes from making, shipping, and recycling the hardware. It is part of the footprint before the hardware is even switched on. It often makes up **most** of a laptop’s total footprint.

We spread embodied carbon over the hardware’s lifetime through **amortization**. Keeping a laptop for 5 years instead of 4 reduces its annual share by 20%.

### SCI (Software Carbon Intensity)

**SCI** is a GSF specification that became the **ISO/IEC 21031:2024** standard.

$$\text{SCI} = \frac{(E \cdot I) + M}{R}$$

| Term | Meaning | Unit |
|---|---|---|
| **E** | energy consumed by the software | kWh |
| **I** | grid carbon intensity | gCO2e/kWh |
| **M** | share of the hardware’s embodied emissions allocated to the software | gCO2e |
| **R** | **functional unit** | for example, “1 training run” |

For **M**, we use the SCI allocation formula.

$$M = TE \times \frac{TiR}{EL} \times \frac{RR}{ToR}$$

- **TE** (**Total Embodied emissions**) is the total embodied carbon of the machine.
- **TiR** (**Time Reserved**) is the time the machine is reserved for our task.
- **EL** (**Expected Lifespan**) is the machine’s expected lifetime.
- **RR/ToR** (**Resources Reserved / Total Resources**, the **resource share**) is the fraction of the machine used (for example, 4 vCPUs out of 32 in the cloud, or 1 for an entire laptop).

Three ideas about SCI often come up in questions.

1. **SCI is a rate.** We divide by $R$. If the application has twice as many users, total emissions double. The SCI stays the same as long as the software is just as efficient. In the course analogy, SCI is like a car’s fuel consumption in L/100 km. The factory’s total emissions are a separate quantity.
2. **Offsets, RECs, and PPAs are excluded.** To reduce SCI, we have to lower $E$, $I$, or $M$.
3. **The course covers three ways to reduce SCI.** **Energy efficiency** lowers $E$, **hardware efficiency** lowers $M$, and **carbon awareness** lowers $I$.

### SCI for AI and the Provider and Consumer boundaries

The GSF’s **SCI for AI** specification adapts SCI to AI systems. It defines two **boundaries** based on who controls each activity.

- The **Provider boundary** covers the team that builds the model, including data preparation, training, failed experiments, and evaluation. Typical units are per training run, per FLOP, or per training token.
- The **Consumer boundary** covers whoever uses the model in production, including inference and serving. Typical units are per inference, per token, or per request.

For our classifier, the assignment suggests $R$ = **1 training run** (Provider) and $R$ = **1,000 predictions** (Consumer).

### Carbon-aware computing

The idea is to do more computing when and where electricity is cleaner.

- **Temporal demand shifting** means delaying flexible work, such as training, backups, or CI, until a time when $I$ is low.
- **Spatial demand shifting** means running the work in a region with a cleaner grid.
- **Demand shaping** means adjusting how much computing we do based on the grid’s carbon intensity, for example by using a smaller model during high-carbon hours.

### The tools

- **CodeCarbon** is a Python library that estimates how much energy a block of code uses. `OfflineEmissionsTracker` runs offline and also provides a country’s annual average grid intensity.
- **Impact Framework (IF)** is a GSF tool. We describe the observations and a calculation **pipeline** of **plugins** in a YAML file called the **manifest**. The `if-run` command performs the calculations and writes an output manifest. This makes the calculations transparent and reproducible.
- **Carbon Aware SDK** is a GSF tool with a web API and a command-line interface. It gives the current or forecast carbon intensity and the best time window to start a job. It relies on commercial providers (WattTime and Electricity Maps) that require API keys.

## 3. What we did, step by step

### Step 1 — Instrument the pipeline (measure E)

- **Machine.** A **13-inch MacBook Air with an Apple M4** (10 cores, 16 GB of RAM, 256 GB SSD) in Belgium.
- **Tool.** CodeCarbon 3.3.3, the same version as in the course lab.
- **Problem 1. The power sensors require administrator privileges.** On an Apple Silicon Mac, CodeCarbon needs those privileges to read the sensors. It therefore estimates CPU power as (CPU load) × (reference power) and adds an estimate for RAM (3 W here).
- **Problem 2. We need a reference power value.** Apple does not publish a **TDP** (**Thermal Design Power**) for the M4. We use **20 W**, the peak power limit (**PL2**) that Notebookcheck measured on this laptop. This is also the value in CodeCarbon’s table for the M4. The course notebook used 30 W for an M1 Pro. The sustained power limit (**PL1**) of this fanless laptop is only about 8 W, so our $E$ is likely a **high estimate**.
- **Problem 3. Other programs were running on the laptop.** We use `tracking_mode="process"` so that CodeCarbon counts CPU time only for **our** Python process.
- **Problem 4. The tasks are very short.** One training run takes about 1 s, and one inference pass takes about 25 ms. CodeCarbon samples power periodically, so a single run would give a noisy measurement. As required, we measure **100 loops** with one tracker and divide the total by 100. We start with an unmeasured **warm-up** training run, which also gives us the model we use for inference.
- **What we measure.** **Training** runs `make_classifier().fit(...)` on 21,113 rows. **Inference** runs `model.predict(...)` on the 4,525 test rows.

### Step 2 — Choose I, M, and R

- **I = 149.82 gCO2e/kWh.** This is the Belgian grid’s 2025 annual average, taken from CodeCarbon’s offline tracker. The data comes from Ember and the Energy Institute and was compiled by **Our World in Data**.
- **M**
  - **TE.** Apple publishes a **Product Environmental Report**. The 13-inch M4 MacBook Air (256 GB) emits **120 kgCO2e** over its entire life cycle, with 25% attributed to the use phase. That breakdown is for the 15-inch model, and we assume the same breakdown here. We subtract the use phase to avoid counting the electricity twice, since $E \cdot I$ already includes it. **TE = 0.75 × 120 = 90 kgCO2e**.
  - **EL = 4 years.** This is the period of use Apple assumes for macOS devices.
  - **RR/ToR = 1.** We reserve the whole laptop for our task.
  - **TiR.** The **wall-clock time** measured for one run.
- **R.** We use 1 training run for the Provider and 1,000 predictions for the Consumer. An inference pass predicts 4,525 rows, so $R$ = 4.525 groups of 1,000 predictions.

### Step 3 — Calculate the two SCI scores

The Python function `sci_terms` follows the formula exactly.

### Step 4 — Run a carbon-aware simulation with Impact Framework

- **Why did we choose IF?** The Carbon Aware SDK is a service with a web API and a command-line interface that queries commercial providers using API keys. The assignment allows IF manifests, which run offline. We use `if-run` version 1.1.1 via `npx`.
- **Grid data.** We use **hourly intensities for May 15, 2025** from the course lab, covering 6 countries. They come from Fraunhofer ISE’s **Energy-Charts** (generation mix × 2014 IPCC emissions factors) and, for the United Kingdom, from the **NESO Carbon Intensity** API.
- **The manifest** is generated by the notebook. It has one component per country, with 24 observations. Each observation represents “one training run started at that hour” and uses the measured $E$ and $TiR$ and the hourly $I$. The **pipeline** uses only **built-in** plugins.
  1. `Multiply` calculates $O = E \times I$.
  2. `SciEmbodied` calculates $M = TE \times TiR / EL \times$ usage-ratio (usage-ratio = 1 = $RR/ToR$).
  3. `Sum` calculates $O + M$.
  4. `Sci` divides by $R$ = 1 training run.
- **Check.** An extra component uses the annual Belgian $I$. IF returns exactly the same SCI as the Python calculation, which an `assert` checks in the notebook.
- **Strong assumption.** The hardware and $E$ are the same in all scenarios, so only $I$ changes. “Running in France” means running the same job on an equivalent machine connected to the French grid, for example in a cloud region.

## 4. How to read our results

### The two SCI scores (latest notebook run)

| Stage (boundary) | R | TiR per R | E per R | O | M | SCI |
|---|---|---|---|---|---|---|
| Training (Provider) | 1 training run | 1.28 s | 6.11 mWh | 0.916 mg | 0.911 mg | **1.83 mgCO2e / training run** |
| Inference (Consumer) | 1,000 predictions | 6.0 ms | 0.0298 mWh | 0.0045 mg | 0.0043 mg | **0.0088 mgCO2e / 1,000 predictions** |

Here is how to interpret the scores.

- **Order of magnitude.** One training run emits about **2 milligrams** of CO2e. The absolute amount is tiny. It takes about 550 training runs to reach 1 gram.
- **M ≈ 50%** of the score. The laptop uses little power (about 17 W) on a fairly clean grid. Its operational emissions rate (17 W × 149.82 g/kWh ≈ 0.7 mg/s) is close to its embodied emissions rate (TE/EL = 90 kg / 4 years ≈ 0.7 mg/s). The laptop’s manufacture therefore contributes about as much as the electricity, regardless of how long the computation takes. Both O and M are proportional to time.
- **Crossover point.** 1 training run ≈ **210,000 predictions**. If the model serves more predictions than that, inference accounts for most of its life-cycle footprint. This is typical in production.
- **Variability.** Across 4 notebook runs, the training SCI ranged from 1.31 to 1.83 mg and the inference SCI from 0.0053 to 0.0088 mg. The order of magnitude and the share of $M$ (44 to 50%) are stable.

### The carbon-aware simulation (mgCO2e per training run)

| Grid | Average I (g/kWh) | Daily average SCI | vs. Belgium | Worst / best hour | Reduction from temporal shifting |
|---|---|---|---|---|---|
| Poland | 490.9 | 3.91 | +140% | 4.77 / 2.92 | 39% |
| Germany | 242.4 | 2.39 | +47% | 3.03 / 1.72 | 43% |
| Belgium (local) | 118.1 | 1.63 | — | 1.76 / 1.43 | 19% |
| United Kingdom | 103.3 | 1.54 | −6% | 1.90 / 1.28 | 33% |
| Sweden | 27.7 | 1.08 | −34% | 1.12 / 1.06 | 5% |
| France | 22.8 | 1.05 | −36% | 1.07 / 1.03 | 4% |

Three points to remember.

1. **Temporal shifting.** In Belgium, moving from 06:00 UTC (the morning peak, with little solar yet) to 16:00 UTC (the end of the afternoon dip, with solar and wind) reduces $I$ by 39%. SCI falls by only 19% because $M$ stays constant. The reduction is larger where grid intensity varies widely during the day (43% in Germany). It is very small in France and Sweden, where the grids are already clean all day. The best hour depends on the grid. It falls in the afternoon on grids with a lot of solar power and at night in the UK, where wind power plays a larger role.
2. **Spatial shifting.** Training on the French or Swedish grid reduces SCI by 36% and 34%, respectively, compared with Belgium. Combining both shifts gives a 42% reduction when comparing France at its best hour with Belgium at its worst hour.
3. **The embodied carbon floor.** Moving from Belgium to France cuts $O$ by 81% (0.722 → 0.140 mg). $M$ stays at 0.911 mg. On a clean grid, $M$ makes up more than 80% of SCI and sets a floor that shifting alone cannot lower. To lower that floor, we can reduce computation time (TiR), keep the machine longer (EL), or share it more efficiently (RR/ToR).

The figure in the report (`report/figures/2_carbon_aware.pdf`) shows (a) hourly SCI with a dotted line for the $M$ floor and (b) stacked bars for each country with $O$ (blue) and $M$ (gray).

## 5. Limitations and assumptions to know for the oral defense

- **We estimate E with a power model.** Direct sensor readings were unavailable. The model uses CPU load × 20 W + 3 W for RAM. The actual power of a fanless M4 can drop to around 8 W under sustained load, so we probably overestimate $E$.
- **The laptop is shared.** Process mode excludes other programs from the calculation. Those programs can still slow ours down, increasing run time and therefore $M$ and RAM energy use. That explains why the results vary between runs.
- **I is an annual average.** The scores use an annual average. The grid intensity at the exact hour of measurement may differ. May 15, 2025 (118 g/kWh on average in Belgium) was cleaner than the annual average (150 g/kWh), partly thanks to spring solar generation.
- **M** relies on Apple’s report and its own life-cycle assessment (**LCA**) assumptions, a breakdown given for the 15-inch model, and an assumed lifetime of 4 years.
- **We use a single day** of grid data from May. Solar contributes less in winter and the daily profiles change.
- **The simulation is simplified.** In an actual cloud deployment, the hardware, **PUE** (data center overhead such as cooling), the server’s $M$, and data transfer would also vary. We isolate the effect of $I$.
- **Boundary.** We count only the computation on the laptop (CPU and RAM). The boundary excludes the network, storage, display, failed training runs, and hyperparameter tuning.

## 6. Likely questions and short answers

**Q1. Why calculate two SCI scores?**
SCI for AI distinguishes between the Provider, who trains the model, and the Consumer, who uses it. They have different ways to reduce emissions. Training happens once, and inference is repeated.

**Q2. Why average over 100 loops?**
One run takes about 1 s for training or 25 ms for inference. CodeCarbon samples periodically, and startup adds noise. A measurement over 100 loops is more stable. We then divide by 100.

**Q3. Why use `tracking_mode="process"`?**
Other programs were running on the machine. In machine mode, their energy use would have been attributed to our classifier. Process mode counts only the CPU time of our process.

**Q4. Where does the 20 W value come from?**
Apple does not publish a TDP. Notebookcheck measured a peak power of 20 W on the MacBook Air M4. CodeCarbon uses the same value for the M4. It is on the high side, since sustained power is about 8 W.

**Q5. Why subtract 25% from Apple’s 120 kg?**
That 25% represents electricity consumed during use. It is already included in $E \cdot I$. Keeping it in $M$ would count it twice.

**Q6. Why does M contribute so much for such a small computation?**
$M$ is proportional to the time reserved. Every second of use accounts for a share of the laptop’s manufacturing emissions. On a fairly clean grid like Belgium’s, that share is of the same order of magnitude as the emissions from electricity.

**Q7. Why did we choose Impact Framework over the Carbon Aware SDK?**
The SDK queries commercial providers (WattTime and Electricity Maps) using API keys. The assignment allows Impact Framework manifests, which run offline and give reproducible results.

**Q8. What does the IF manifest actually do?**
For each country and hour, it takes $E$, $I$, and $TiR$ and runs four plugins in order. It uses `Multiply` ($O$), `SciEmbodied` ($M$), `Sum` ($O+M$), and `Sci` (÷ $R$). A control component returns the same SCI as the Python calculation.

**Q9. Is carbon-aware shifting worthwhile here?**
The relative reduction can reach 42%. The absolute savings are small. SCI is about 1.8 mg of CO2e per training run and the saving is less than 1 mg. The same approach matters for large models or tasks repeated thousands of times.

**Q10. What are the trade-offs of carbon-aware scheduling?**
Waiting delays the result, so temporal shifting works for flexible jobs such as training. Real-time inference needs an immediate response. Moving to another region involves data transfers, privacy constraints (Adult contains personal data), and different hardware. We also need forecasts of $I$, which can be wrong. Finally, $M$ limits the savings.

**Q11. Why is the afternoon cleaner than the night in Belgium?**
On May 15, solar power and afternoon wind create a dip in carbon intensity from about 11:00 to 16:00 UTC. At night, solar generation stops and fossil fuel plants (gas) supply a larger share. The United Kingdom relies more heavily on wind, and the pattern was reversed there that day.

**Q12. How can we reduce SCI further?**
To reduce $E$ and $TiR$, use a simpler model, run fewer iterations, or train less often. To reduce $M$, keep hardware longer or share machines. To reduce $I$, shift when or where the job runs. The calculation excludes carbon offsets.

**Q13. Can SCI fall while total emissions rise?**
Yes. SCI is a rate per functional unit. If use increases (for example, more predictions), total emissions can rise even if each prediction gets cleaner. This is the **rebound effect** covered in the course.

**Q14. What is the biggest source of uncertainty?**
The power model (a 20 W reference value without a sensor reading) and sharing the machine. The absolute values are estimates. Relative comparisons, such as the share of $M$ and the savings from shifting, are more reliable.

**Q15. Why do the results vary from run to run?**
Run time depends on how busy the machine is. A longer run means more energy used by RAM, more CPU waiting time between threads, and a larger $M$. Across 4 runs, training SCI ranged from 1.31 to 1.83 mg.
