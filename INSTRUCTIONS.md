# Project instructions — Responsible AI

Markdown version of the project statement (`Project.pdf`, INFO-H420 Process Modeling, Data Pipelines, and Responsible AI, available on UV). The requirements are restated section by section. If in doubt, the PDF on UV is the reference.

**Goal:** combine responsible data science principles to study an ML pipeline. The pipeline is a classifier that predicts whether someone has an income ">50K" on the Adult dataset. The project investigates several responsible AI aspects of this pipeline.

## 0. Download the dataset

- Download the Adult data files from the UCI repository, agreeing to its license.
- Direct link to `adult.data`: https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
- Already in this repository: `data/adult.data`.

## 1. Classification

- Preprocess the data and binarize **Age**.
- Split the data into **train, validation and test** sets.
- Train a classifier, referred to as **the classifier**.
- Measure its performance on the test set.

## 2. Sustainability

Evaluate the environmental impact of training the baseline classifier, using standards and tools from the Green Software Foundation (GSF).

**Software Carbon Intensity (SCI)**

- Instrument the training pipeline to measure energy consumption **E**. Use either GSF's Impact Framework or lightweight Python hardware telemetry, combined with the SCI specification:

  `SCI = ((E · I) + M) / R`

- Compute two separate SCI scores:
  - **training** (Provider boundary);
  - **inference on the test set** (Consumer boundary).
- Both stages are fast on Adult, so average the measurements over **100 loops** per stage to get stable readings.
- Define appropriate AI functional units **R**, e.g. per training run for training and per 1,000 predictions for inference.
- Document the assumptions for grid carbon intensity **I** and embodied hardware emissions **M**.

**Carbon-aware simulation**

- Use GSF's Carbon Aware SDK, or Impact Framework manifests, to simulate how shifting the training workload changes the SCI score:
  - in **time**, e.g. training during peak vs off-peak renewable energy hours;
  - and/or in **location**, e.g. running locally vs in a low-carbon cloud region.
- Report the findings and discuss the trade-offs of carbon-aware scheduling.

## 3. Fairness

- Protected attributes: **Age** and **Sex**.
- Assess the group fairness of the classifier with a fairness metric of your choice.
- Apply a technique to make the classifier fair: **the fair classifier**.
- Report the chosen metric for both the classifier and the fair classifier.

## 4. Privacy

- Sensitive attributes: **Age** and **Sex**.
- Compute a cross-tabulation of the number of people in each combination of values of the two sensitive attributes.
- Apply **local differential privacy** to each individual's answers about their Age and Sex, and create a private dataset. Exploring several **ε** values is encouraged.
- Cross-tabulate the private data and **estimate** how many people exist in each combination of values. Quantify the estimation errors.
- Split the private data in the same way as in §1 and train a classifier: **the private classifier**.
- Measure its performance. Does privacy affect model performance compared to the classifier?

## 5. Privacy and fairness

- Use the same fairness metric and mitigation method as in §3. The PDF says "(2)", which is last year's numbering for the fairness section.
- Create a fair version of the private classifier: **the private+fair classifier**.
- Act as an auditor who has access to the **real** values of Age and Sex. Using these real values, measure the fairness of the private+fair classifier and compare it with the fair classifier.
- Draw conclusions.

## 6. Explainability

- Study the explainability of the **private classifier**.
- Identify instances where the model is wrong but highly confident, and explain them.
- With access to the real values of Age and Sex, investigate whether the noisy values of these attributes cause the model to be confident and wrong.

## 7. Explainability and LLMs

- Select an explainability method and build a natural-language interface to it.
- The idea is to take an explanation, such as feature-importance pairs or examples, and present it as text a person can easily understand.
- Small LLMs running locally are suggested, e.g. with [LM Studio](https://lmstudio.ai).

## 8. Free exploration

- Explore the dataset and report interesting insights from a responsible data science perspective.

## Practical instructions

- **Weight:** 30% of the overall grade, i.e. 6/20.
- **Groups:** six people, formed via "Group Choice for Project" on UV.
- **Deliverable:** a short report presenting the solution to each exercise, with justifications for the choices and assumptions made.
- **Submission:** upload the report and any supporting files to "Project" on UV by **December 10**. The PDF says 2025, but it was published in November 2026.
