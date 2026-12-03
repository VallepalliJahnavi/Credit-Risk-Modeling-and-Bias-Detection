# AI-Powered Credit Risk Decisioning Platform

### The Cost of Caution: Why Strictness Does Not Equal Safety in Credit Risk Modeling

**Capstone Project | Vaijayanti Deshmukh & Jahnavi Vallepalli**

![Python](https://img.shields.io/badge/Python-3.10-blue) ![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange) ![FastAPI](https://img.shields.io/badge/API-FastAPI-teal) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Kafka](https://img.shields.io/badge/Streaming-Apache%20Kafka-black)

## 1. Project Overview

This capstone explores how machine learning, explainable AI, fairness monitoring and event streaming can be integrated into a credit risk decisioning platform. Rather than treating credit scoring as a standalone classification problem, the project examines the trade-offs between risk, approval rates, fairness and profitability under different decision thresholds.

The platform combines an XGBoost classifier, a business rule engine, a FastAPI scoring service and an interactive Streamlit dashboard. Apache Kafka provides an event-streaming layer for decision monitoring.

## 2. Problem Statement

Automated credit decisions can be difficult to interpret, particularly when applicant information is incomplete or high-risk classes are underrepresented. Selecting a decision threshold solely on the basis of strictness may also overlook financial and inclusion trade-offs. This project investigates these issues and provides an interactive prototype for transparent credit risk analysis.

## 3. Objectives

- Predict applicant credit risk using supervised machine learning.
- Address missing values and minority-class imbalance.
- Evaluate approval thresholds against risk, fairness and business outcomes.
- Provide applicant-level explanations using SHAP and natural-language summaries.
- Monitor demographic differences in model outputs.
- Deliver decision events through Kafka and visualize them in Streamlit.

## 4. System Architecture

```mermaid
flowchart TD
    A[Applicant input / Streamlit] --> B[FastAPI /predict]
    B --> C[Feature Store]
    C --> D[XGBoost classifier]
    D --> E[Risk score and business rules]
    D --> F[SHAP explanation]
    E --> G[Natural-language summary]
    F --> H[API response]
    G --> H
    H --> A
    H --> I[Kafka producer]
    I --> J[credit_decisions topic]
    J --> K[Streamlit consumer / Live tab]
    J -. Optional persistence .-> L[PostgreSQL consumer]
    L -. Historical analytics .-> M[Overview and Fairness]
```

The diagram describes the intended integrated architecture. Earlier implementations wrote directly to PostgreSQL; the Kafka-based Live tab consumes events directly. Historical database analytics and Kafka-only monitoring can coexist, provided the persistence consumer is running where required.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Data processing | pandas, NumPy, openpyxl |
| Machine learning | XGBoost, scikit-learn |
| Statistical analysis | SciPy |
| Explainability | SHAP |
| API | FastAPI, Uvicorn |
| Dashboard | Streamlit, Plotly, Altair |
| Event streaming | Apache Kafka, kafka-python |
| Historical storage | PostgreSQL, psycopg2 |
| Model serialization | joblib |
| NLP | Rule-based summaries; optional LLM integration |

## 6. Dataset

The capstone presentation reports 51,336 observations, 61 features and four target classes in `APPROVED_FLAG` (P1–P4). The data includes income, employment, credit utilization, repayment history, credit inquiries and demographic attributes.

The local training script reads `data/raw_data.xlsx`. Dataset provenance, licensing and the final feature count should be confirmed before public distribution. The presentation also reports 70 selected columns including the target, which needs reconciliation with the 61-feature count. The saved `feature_columns.pkl` is the authoritative inference schema.

## 7. Data Preprocessing and Feature Engineering

The training workflow standardizes column names, encodes categorical variables, removes `PROSPECTID`, fills missing numeric values and excludes `APPROVED_FLAG` and `CREDIT_SCORE` from predictors. The research presentation additionally describes VIF-based multicollinearity screening and chi-square categorical selection; these steps are not visible in the supplied main training script.

### Inference-time imputation

| Feature | Explicit default |
|---|---:|
| NETMONTHLYINCOME | 3000 |
| CC_UTILIZATION | 0.30 |
| NUM_TIMES_DELINQUENT | 0 |
| TIME_WITH_CURR_EMPR | 24 months |
| ENQ_L12M | 2 |
| ENQ_L3M | 1 |

The feature store fills absent remaining model columns using saved feature means, aligns columns to the training schema, converts values to numeric and fills residual missing values with zero. The training script uses medians for initial numeric missing-value handling. The presentation reports approximately 50–55 imputed features for sparse inference requests; the exact number depends on the supplied fields and saved schema.

### Engineered features

| Feature | Formula |
|---|---|
| dti | utilization / (monthly income + 1) |
| stability | employment months / 12 |
| credit_stress | utilization × (1 + delinquency count) |
| risk_velocity | inquiries in last 3 months / (inquiries in last 12 months + 1) |

The `dti` feature is a utilization-to-income proxy, not a conventional debt-to-income ratio. Engineered features affect predictions only if included in the trained model schema.

### Preprocessing considerations

Training and inference must use identical categorical mappings and feature definitions. The original feature store does not reuse fitted categorical encoders, and its generic mean/zero fallback can affect demographic columns if retained in the schema. Missing delinquency should not automatically be interpreted as evidence of no delinquency in a production system. Fit imputation statistics on training data only to avoid leakage.

## 8. Model Training

The model uses XGBoost with a stratified 80/20 train-test split (`random_state=42`).

| Hyperparameter | Value |
|---|---:|
| n_estimators | 500 |
| max_depth | 8 |
| learning_rate | 0.1 |
| subsample | 0.9 |
| colsample_bytree | 0.9 |

Class imbalance is addressed in the supplied training code using `compute_class_weight('balanced')` and per-sample weights. The presentation also reports targeted oversampling, but its implementation and before/after P3 recall measurements were not supplied.

The four-class training code groups P1/P2 as lower risk and P3/P4 as higher risk for KS evaluation. For this mapping, the model risk score is `100 * (P(P3) + P(P4))`. Verify the actual label mapping before deployment; using only `probs[1]` would be inconsistent with this four-class definition.

### Business rules

The prototype includes rule overlays for elevated delinquency, utilization and low income. These rules adjust the final decision score separately from the model probability. They are illustrative policies, not validated lending criteria.

## 9. Results and Threshold Analysis

Reported capstone results (not independently reproduced here):

| Metric | Reported result |
|---|---:|
| KS statistic | 0.5222 |
| Macro F1 | Approximately 0.70 |
| Selected threshold | 0.50 |
| Disparate impact ratio at 0.50 | 1.0430 |

| Threshold | Approval rate | Default rate (fraction) | DIR |
|---:|---:|---:|---:|
| 0.1 | 73.52% | 0.0000 | 1.0444 |
| 0.2 | 73.52% | 0.0000 | 1.0444 |
| 0.3 | 73.52% | 0.0000 | 1.0444 |
| 0.4 | 73.53% | 0.0001 | 1.0443 |
| 0.5 | 73.58% | 0.0007 | 1.0430 |
| 0.6 | 73.66% | 0.0011 | 1.0439 |
| 0.7 | 73.79% | 0.0026 | 1.0432 |
| 0.8 | 74.44% | 0.0082 | 1.0391 |
| 0.9 | 74.44% | 0.0082 | 1.0391 |

The presentation selects 0.5 as a candidate operating point and describes a profit model of ₹2,000 per good loan and ₹10,000 loss per default. The table shows approval rates increasing with the threshold, alongside higher reported default rates. It does not by itself establish that 0.5 maximizes profit or that strictness increases default risk. Confirm the threshold direction, default-rate denominator, observed outcome labels, profit calculations and uncertainty on an untouched test set. A near-zero simulated default rate is not proof of zero real-world default risk.

## 10. Explainable AI and NLP

SHAP is intended to identify applicant-specific model contributions and display positive and negative effects on a clearly identified model output. Global `feature_importances_` is not SHAP and should not be labeled as applicant-level attribution. For multiclass models, specify the class or combined risk output being explained.

Natural-language summaries describe relevant financial factors and rule overrides alongside the prediction. The baseline API uses deterministic text generation. An optional LLM can translate verified model and rule evidence into plain language; it should not independently make credit decisions or invent reasons. The supplied project history does not establish a fully functioning LLM integration.

## 11. Fairness Monitoring

The dashboard includes gender-based risk comparisons, income-versus-risk scatter plots, marital-status box plots, delinquency analysis and risk-score histograms. These are exploratory diagnostics rather than proof of fairness.

The project describes an imputation validation protocol comparing paired predictions across age and gender strata on approximately 10,000 hold-out records. Metrics include approval-rate changes, mean predicted probability shifts and distributional comparisons using KS. The reported acceptance criteria are a two-percentage-point approval-rate differential and a 0.03 mean probability shift. The described approval-rate changes were under one percentage point. Validation code and detailed group results were not supplied, so these claims require reproducible supporting evidence.

Future evaluation should include group sample sizes, confidence intervals, missingness tests, error-rate disparities and outcome-based fairness metrics. DIR close to one alone does not establish absence of discrimination.

## 12. Dashboard

| Tab | Functionality |
|---|---|
| Overview | Decision counts, approval trends and risk distributions |
| Decision Engine | Applicant form, API scoring, risk gauge, explanations |
| Fairness | Demographic and financial risk comparisons |
| Live | Kafka events, color-coded decisions, risk charts and recent history |

Kafka events are retrieved with `consumer.poll()` and can be retained in Streamlit session state for a rolling history. Session history is not permanent storage; older events can only be replayed if retained in Kafka or persisted elsewhere. A 10-second refresh interval provides near-real-time UI updates, not guaranteed sub-second delivery.

## 13. Getting Started

The following commands assume the project layout shown below and a locally configured Kafka broker. Adjust paths to match the actual repository.

```text
project/
├── data/
│   └── raw_data.xlsx
├── models/
│   ├── main_train.py
│   ├── model.pkl
│   ├── feature_columns.pkl
│   ├── feature_means.pkl
│   ├── src/feature_store.py
│   ├── api/main.py
│   └── dashboard/app.py
└── README.md
```

### Install dependencies

```bash
conda create -n credit_env python=3.10 -y
conda activate credit_env
python -m pip install pandas numpy openpyxl xgboost scikit-learn scipy joblib fastapi uvicorn streamlit plotly altair shap kafka-python psycopg2-binary requests streamlit-autorefresh
```

For optional LLM summaries, install `openai` and configure `OPENAI_API_KEY` securely. Never commit credentials or real applicant records.

### Train the model

From the project root, assuming the training script is in `models/`:

```bash
python models/main_train.py
```

### Configure Kafka

Start your installed Kafka broker using the instructions for its version (modern Kafka uses KRaft; older installations may require ZooKeeper). With a broker listening on `localhost:9092`, create the topic:

```bash
kafka-topics --bootstrap-server localhost:9092 --create --if-not-exists --topic credit_decisions --partitions 1 --replication-factor 1
```

### Start the API and dashboard

In separate terminals from the project root:

```bash
uvicorn models.api.main:app --reload --port 8000
```

```bash
streamlit run models/dashboard/app.py
```

- API documentation: http://localhost:8000/docs
- Dashboard: http://localhost:8501

If Overview or Fairness still reads PostgreSQL, start PostgreSQL and configure the existing `creditdb` database and `decisions` table. Run the persistence consumer if using Kafka-to-database storage. A Kafka-only Live tab does not require PostgreSQL, but other tabs may still depend on it.

## 14. Example API Request

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"NETMONTHLYINCOME":5000,"CC_UTILIZATION":0.3,"NUM_TIMES_DELINQUENT":0,"TIME_WITH_CURR_EMPR":36,"ENQ_L12M":2,"ENQ_L3M":1,"AGE":30,"GENDER":"M","MARITALSTATUS":"Single"}'
```

The API response includes `risk_score`, `decision`, `summary`, `probs` and, in versions with explanations enabled, `top_factors`. Actual values depend on the saved model and rule configuration. Demographic fields should be retained for auditing rather than used as unvalidated lending decision criteria.

## RAG and GraphRAG for Explainable Credit Risk Decisioning

To extend the AI-Powered Credit Risk Decisioning Platform, we implemented and evaluated Retrieval-Augmented Generation (RAG) and Graph Retrieval-Augmented Generation (GraphRAG) to improve the accuracy, relevance, and contextual grounding of AI-generated credit risk explanations.

The framework compares three approaches:

- Standalone Large Language Model (LLM)
- Traditional Retrieval-Augmented Generation (RAG)
- Graph Retrieval-Augmented Generation (GraphRAG)

All three approaches use Llama 3.2 3B through Ollama, enabling local inference without external API keys or paid API services.

### Knowledge Base

A domain-specific knowledge base was developed using 20 structured text passages covering:

- Credit risk assessment and XGBoost classification
- Risk scoring and threshold optimization
- SHAP and model explainability
- Fairness and disparate impact
- Feature engineering and missing value imputation
- Profitability and financial inclusion
- FastAPI, Apache Kafka, and Streamlit
- Responsible AI and data privacy

The knowledge base was constructed from project-specific concepts rather than external regulatory documents. Each passage contains a unique document identifier, topic, textual content, and associated concepts.

### Traditional RAG

Traditional RAG retrieves relevant information from the knowledge base before generating a response.

The implementation uses:

- Sentence Transformers: `all-MiniLM-L6-v2`
- Embedding dimensions: 384
- Vector storage: NumPy-based in-memory embeddings
- Similarity metric: Cosine similarity
- Chunking strategy: Manually structured, topic-based passages
- Retrieval strategy: Top-K retrieval (K = 4)
- Generation model: Llama 3.2 3B

The retrieved passages are incorporated into the LLM prompt alongside the user question and grounding instructions. The model generates context-aware responses with supporting document citations.

### GraphRAG

GraphRAG extends traditional vector retrieval by incorporating relationships between credit risk concepts through a knowledge graph.

The knowledge graph was constructed using NetworkX with a manually designed schema and deterministic graph construction.

| Graph Component | Count |
|---|---:|
| Knowledge Documents | 20 |
| Concept Nodes | 30 |
| Total Nodes | 50 |
| Edges | 70 |
| Node Types | 2 |
| Relationship Types | 1 |

The graph contains document nodes and concept nodes connected through document-concept associations.

GraphRAG initially identifies the three most semantically relevant documents and performs graph traversal through their associated concepts to discover additional relevant information.

The final retrieval score combines semantic similarity and graph relevance:

Final Score = (0.7 × Semantic Similarity) + (0.3 × Graph Relevance)

The four highest-ranked documents are subsequently provided to the LLM for response generation.

This hybrid retrieval approach enables the system to identify relationships that may not be captured through vector similarity alone.

![Credit Risk Knowledge Graph](evaluation/knowledge_graph.png)

### System Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Custom Python Orchestrator]

    C[Credit Risk Knowledge Base] --> D[MiniLM Embeddings]
    C --> E[NetworkX Knowledge Graph]

    B --> F[Standalone LLM]
    B --> G[Traditional RAG]
    B --> H[GraphRAG]

    D --> G
    D --> H
    E --> H

    F --> I[Llama 3.2 - Ollama]
    G --> I
    H --> I

    I --> J[Generated Explanation]
    J --> K[Evaluation Framework]

    K --> L[Answer Quality]
    K --> M[Retrieval Performance]
    K --> N[Computational Efficiency]

## 15. Limitations and Future Work

- Reconcile feature counts, preprocessing and categorical encoders across training and inference.
- Quantify P3 recall before and after imbalance handling on an untouched test set.
- Validate threshold profitability and default rates against observed outcomes.
- Reproduce imputation fairness tests and extend fairness metrics.
- Verify true local SHAP explanations and reliable optional LLM summaries.
- Add durable event identifiers, deduplication, replay and broker failure handling.
- Introduce authentication, privacy controls, monitoring and cloud deployment.

This is an academic prototype, not a validated or production-ready lending system.

## 16. References

- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. https://doi.org/10.1145/2939672.2939785
- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. https://arxiv.org/abs/1705.07874
- [XGBoost documentation](https://xgboost.readthedocs.io/)
- [SHAP documentation](https://shap.readthedocs.io/)
- [Apache Kafka documentation](https://kafka.apache.org/documentation/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Streamlit documentation](https://docs.streamlit.io/)

Additional literature cited in the capstone presentation should be checked against the original publications before inclusion.

## 17. Conclusion

The project demonstrates an integrated approach to credit risk modeling, decision explanation, threshold analysis and event-driven monitoring. Its central research question is whether more restrictive decision policies necessarily produce better outcomes. The reported simulation highlights the importance of evaluating risk, inclusion and profitability jointly, while further validation is needed before drawing conclusions about real-world lending performance.
