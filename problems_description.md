### 1. Credit Risk Prediction & Dynamic Loan Decision System
- **Style:** Sequential (`NN → Fuzzy`)
- **Problem Definition:** Banks need to both estimate a borrower's statistical probability of default from historical data *and* apply human-interpretable lending policies (which depend on vague business criteria like "high debt ratio" or "moderate risk") to decide loan approval and interest tier.
- **Inputs & Outputs:**
  - *NN Inputs:* Tabular applicant features (income, loan amount, credit history, employment length, existing debts).
  - *NN Output:* Predicted **Probability of Default** $P(\text{default}) \in [0, 1]$.
  - *Fuzzy Inputs:* NN's predicted default probability + Debt-to-Income (DTI) ratio + Loan-to-Value / Credit History length.
  - *Final System Output:* Crisp **Loan Approval Score** (0–100) mapping to *Approve (Low Rate) / Approve (Standard) / Manual Review / Reject*.
- **Suggested Dataset:** German Credit Data (UCI) or Loan Default Prediction (Kaggle).
- **Why It Is Appropriate:** An NN excels at learning hidden non-linear default patterns from historical data, while a Fuzzy system enforces transparent, regulator-friendly banking rules on borderline cases instead of a harsh 0.5 binary cutoff.

---

### 2. Predictive Maintenance & Machine Intervention Scheduler
- **Style:** Sequential (`NN → Fuzzy`)
- **Problem Definition:** Industrial equipment generates continuous sensor readings (temperature, vibration, torque, rotational speed). Predicting *whether* a machine might fail is not enough—factories need a prioritized maintenance action that balances failure risk with current machine load and wear.
- **Inputs & Outputs:**
  - *NN Inputs:* Raw normalized sensor telemetry (air temp, process temp, RPM, torque, tool wear).
  - *NN Output:* **Failure Probability** (or Remaining Useful Life estimate).
  - *Fuzzy Inputs:* NN's failure probability + Tool Wear level + Operating Stress (Torque × RPM).
  - *Final System Output:* **Maintenance Priority Index** (0–100) → *Normal Operation / Schedule Routine Check / Urgent Maintenance / Immediate Shutdown*.
- **Suggested Dataset:** AI4I 2020 Predictive Maintenance Dataset (UCI / Kaggle — 10,000 rows, clean & well-documented).
- **Why It Is Appropriate:** Sensor patterns leading to failure are too complex to hand-code as rules (ideal for NN), while translating failure risk into safe operational actions naturally relies on expert engineering rules with overlapping linguistic terms like *Moderate Wear* and *High Stress* (ideal for Fuzzy Logic).

---

### 3. Smart Bike-Sharing Demand Forecasting & Fleet Rebalancing System
- **Style:** Sequential (`NN → Fuzzy`)
- **Problem Definition:** Urban bike-sharing networks frequently suffer from empty stations during rush hours and overcrowded stations during off-peak periods. Predicting raw hourly demand alone is not enough—fleet operators need a smart operational policy that combines forecasted demand with current station bike availability and time-of-day urgency to prioritize rebalancing trucks.
- **Inputs & Outputs:**
  - *NN Inputs:* Weather and temporal features (Hour using cyclical sin/cos encoding, Temperature, Humidity, Wind Speed, Visibility, Solar Radiation, Rainfall, Snowfall, Season, Holiday, Functioning Day).
  - *NN Output:* Predicted **Hourly Bike Rental Demand** (continuous regression output).
  - *Fuzzy Inputs:* NN's predicted demand + Current Station Inventory Ratio (% of docks filled) + Time-of-Day Urgency (Off-Peak / Moderate / Rush Hour).
  - *Final System Output:* Crisp **Rebalancing Priority Index** (0–100) mapping to *No Action / Monitor / Schedule Restock / Urgent Dispatch* (or exact number of bikes to restock).
- **Suggested Dataset:** UCI Seoul Bike Sharing Demand Dataset (8,760 hourly rows, single clean CSV, zero missing values, strongly non-linear regression target).
- **Evaluation Plan:**
  - *NN Stage:* Evaluate demand prediction accuracy using RMSE, MAE, and $R^2$ on a held-out test set (and compare against a simple linear baseline to justify the NN).
  - *Full Hybrid System:* Run a station stockout simulation over test days comparing **No Rebalancing** vs. **Fixed-Threshold Rule** vs. **Hybrid `NN → Fuzzy`** on two concrete metrics: **Unmet Demand (Lost Rides)** and **Total Truck Dispatches (Operational Cost)**.
- **Why It Is Appropriate:** Hourly bike demand has complex non-linear patterns (bimodal rush-hour peaks, temperature sweet-spots, sharp drops during rain/holidays) that linear models fail to capture (ideal for a from-scratch NN), while fleet dispatching naturally follows human operational rules with vague overlapping concepts like *High Forecasted Demand* and *Critically Low Stock* (ideal for Fuzzy Logic).
