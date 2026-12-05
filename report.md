# Deconstructing Delays: Modeling Building Permit Review Duration in Seattle

Mark Wang and William Wang
CSE 163, Autumn 2026
Part 3: Report and Code
GitHub repository: https://github.com/xzzwang26/cse163-permit-analysis

## Summary of Questions and Results

1. How is a permit's total time from application to issuance distributed across the stages of plan review, and how does that distribution shift with permit type, project complexity, and neighborhood?

   A single round of hands-on review is a small share of the elapsed time. The median permit spends 97 days in review, of which the first review round accounts for 27 days and the city holds the application for 55; the rest sits in correction and resubmission cycles with the applicant. Residential permits run longer than non-residential ones (median 119 versus 60 days), but duration does not follow a clean neighborhood income gradient, and the slowest individual steps are technical reviews such as Floodplain and Geo Soils.

2. Which attributes of a permit most strongly predict how long review will take, and how accurately can we predict that duration for permits the model has not seen?

   At application time, project scale dominates: housing units added and log estimated cost are the strongest predictors, and the model explains only about 23% of the variance (held-out MAE about 111 days). Once review has started, the correction-related process variables take over, and the mid-process model explains about 72% of the variance (held-out MAE about 50 days). The gain comes from the process variables, not from the choice of algorithm, since random forests and gradient boosting perform almost identically.

3. How much slower are permits that get sent back for corrections than permits approved on the first pass, and are those correction cycles concentrated in particular review types or teams?

   Permits sent back for corrections take a median of 102.5 days, about 2.6 times the 39-day median for first-pass approvals. Corrections concentrate in technical review types, with Drainage at 91.5% and Land Use at 89.3% against about 26% for City Light, and the first cycle carries most of the burden. SHAP confirms that the correction-related variables are the strongest predictors of delay in the mid-process model.

## Motivation

Seattle's construction permitting process has a reputation for being slow, and the delay feeds into the cost of housing and how quickly small businesses can open. In 2025 the city became one of the few large U.S. cities to publish machine-readable data covering its entire permitting pipeline, down to individual review steps, so the delay can now be measured and explained instead of only complained about. Knowing which stage is slow and which factors predict it helps applicants set expectations and helps the city decide where to focus. A descriptive study would show that permits are slow; an explanatory model shows why, separating 'this project is inherently complex' from 'this stage is a bottleneck'. The problem sits where urban policy meets applied machine learning, and because every dataset is public and recent, the work can be reproduced outside the course.

## Dataset

We work with three public datasets, none of which appeared in a CSE 163 assignment or demo. The two Seattle tables were downloaded as CSV through the Socrata API, and the census tables were pulled from the Census Data API. All cleaning, joining, and analysis is done programmatically in Python.

| Dataset | Raw shape | Rows represent | Columns used |
|---|---|---|---|
| Building Permits (data.seattle.gov/dataset/76t5-zqzr) | 194,311 x 41 | One building permit application | PermitNum, PermitClassMapped, PermitTypeMapped, EstProjectCost, TotalDaysPlanReview, DaysInitialPlanReview, DaysPlanReviewCity, DaysOutCorrections, NumberReviewCycles, HousingUnitsAdded, AppliedDate, IssuedDate, Latitude, Longitude, OriginalZip, StatusCurrent |
| Plan Review (data.seattle.gov/d/tqk8-y2z5) | 271,104 x 46 | One review step within one permit | PermitNum, ReviewCycle, ReviewType, ReviewTeam, ReviewResultDesc, ReviewComplexityDesc, ReviewerAssignDate, ReviewerFinishDate |
| ACS 5-Year Estimates (api.census.gov, 2024 acs5) | 495 x 9 | One census tract in King County | GEOID, median household income (B19013), population (B01003), five race count columns |

The raw files are messier than a clean CSV. The numeric duration fields arrive as comma-formatted strings ('4,318'), the two Seattle tables use different date formats ('2006-09-29' versus '2018 Aug 31 12:00:00 AM'), the Plan Review CSV contains a handful of rows with unterminated quotes that break a strict parser, and the permits table holds 83 negative durations plus a few negative values in the reviewer date fields, all clearly entry errors. The census table encodes missing values as negative numbers. Every one of these issues is handled in code: comma strings are stripped and converted, both timestamp styles are parsed, broken lines are skipped, census missing codes become NaN, and negative durations are excluded from the analysis sample.

Two properties of the duration field shape the whole project. TotalDaysPlanReview is absent for 82.6% of permits, and the missingness is structural rather than random: by application year the field is populated 0% of the time before 2014, jumps to 42% in 2018, and settles around 60% from 2020 onward, which points to the city only starting to record these durations in 2018. Permit types that never enter plan review, such as ECA and shoreline exemptions and roof work, are missing it 100% of the time. The 33,794 permits that remain after dropping missing and negative durations are therefore mostly Building and Demolition applications filed since 2018 whose process ran far enough to record timings. Every conclusion in this report describes that population, not all permit activity in Seattle.

## Method

The analysis has three stages, matching the three research questions.

For the first question we decompose the total review time into its stages. Total duration runs from AppliedDate to IssuedDate, and the permits table already stores the intermediate stages: the first round of plan review (DaysInitialPlanReview), the time the city holds the application (DaysPlanReviewCity), and the days waiting outside corrections (DaysOutCorrections). We compare these stages across PermitClassMapped and PermitTypeMapped, and we join permits to census tracts by point-in-polygon on the permit coordinates to see whether duration tracks neighborhood income. In the Plan Review table we measure each individual step as the days from ReviewerAssignDate to ReviewerFinishDate, which lets us identify which review types are slowest.

For the second question we build one row per permit and train regression models. The modeling sample is the 33,737 cleaned permits whose coordinates fall inside a King County tract, which is the cleaned sample of 33,794 minus the permits without usable coordinates. The key design decision is the prediction time point. The application-time model only uses attributes known when a permit is filed: permit class, permit type, log-transformed estimated cost, housing units added, and tract income, population, and racial composition. The mid-process model adds NumberReviewCycles and DaysOutCorrections, which only exist once review has started. Keeping the two feature sets separate is what prevents the cycle count from leaking the future into the application-time forecast. We train a RandomForestRegressor and a GradientBoostingRegressor for each feature set, tune them with grid search under 5-fold cross-validation, and evaluate on a held-out 20% split, reporting mean absolute error, root mean squared error, and R-squared with the cross-validation spread. Median imputation and one-hot encoding live inside the scikit-learn pipeline so that no statistic is ever fitted on test data.

For the third question we use ReviewResultDesc to split permits into those approved on the first pass and those sent back for corrections at least once, and we compare their total durations. We group correction rows by ReviewType to see where corrections concentrate. SHAP values then show whether the correction-related features are among the strongest predictors in the mid-process model, which connects the statistical result to the model's behavior.

## EDA

The exploratory analysis established the facts the rest of the report builds on, and it changed two decisions we had planned.

First, it redefined the analysis sample. Checking the 82.6% missingness against the data showed it was driven by application year and permit type rather than by permits simply being unfinished, so every conclusion is scoped to the 33,794 permits with a usable duration. Second, it produced the stage decomposition: the median first round of review takes 27 days, the median wait outside corrections is 23 days, and the median time the city holds the application is 55 days against a median total of 97. The remaining days sit with the applicant between cycles. At the step level the slowest large review types are Floodplain (median 19 days), Geo Soils (17), Housing (16), and ECA GeoTech (15).

The EDA also produced the three statistical results the report relies on. A two-sided Mann-Whitney U test on 23,667 residential and 10,126 non-residential permits rejects identical duration distributions (U = 1.58e8, p < 0.001); the residential median is 119 days against 60 for non-residential. Spearman's rho between the cycle count and total duration is 0.512 (p < 0.001, n = 33,793). And a direct comparison of revised against first-pass permits gives a revised median of 102.5 days against 39 days, about 2.6 times as long (Mann-Whitney U = 1.18e8, p < 0.001). A chi-square test on each permit-review-type pair's first result, which avoids counting every correction cycle of one permit as separate evidence, rejects independence between review type and corrections (chi2 = 21,504, dof = 15, p < 0.001); Drainage reviews come back with corrections 91.5% of the time and Land Use 89.3%, against 30.9% for Addressing and 25.7% for City Light.

Finally, the EDA forced the machine-learning scoping decision. Because the cycle count and the days outside corrections only exist after review has started, they cannot be features in a model that forecasts duration at application time. This is why the report trains two models instead of one.

## Results

### RQ1: Where the time goes

The median permit in the cleaned sample spends 97 days in review. The first round of hands-on review accounts for only 27 of those days, and the city holds the application for 55 in total; the remaining 42 days sit with the applicant between cycles. A single round of review is therefore a small share of the elapsed time, and the total grows through the back-and-forth of correction and resubmission rather than through any one slow review.

Duration is not uniform across the city, but the differences track project type more than neighborhood. Residential permits run longer than non-residential ones (median 119 versus 60 days), and the Mann-Whitney test rejects identical distributions. By contrast, the income-quintile comparison found no strong monotonic pattern, and the choropleth shows that the slowest tracts cluster south and east of downtown rather than following a clean income gradient. At the step level, the slowest large review types are Floodplain (median 19 days), Geo Soils (17), Housing (16), and ECA GeoTech (15), which are technical reviews rather than the high-volume administrative ones.

[Figure: figures/joined_duration_choropleth.png]

Figure 1: Median review duration by census tract over the cleaned sample. Duration varies across the city, with the darkest tracts south and east of downtown, but the variation does not follow a simple income pattern.

### RQ2: How well duration can be predicted

The two models answer this question very differently, and the gap between them is the most informative result in the report. The application-time model, which only knows what is true at filing, reaches a held-out mean absolute error of about 111 days and an R-squared of about 0.23 (RandomForest MAE 110.69, R-squared 0.229; GradientBoosting MAE 110.59, R-squared 0.225). In plain terms, the attributes known at application explain only about a quarter of the variation in review duration. The mid-process model, which adds the cycle count and the days outside corrections, reaches a held-out MAE of about 50 days and an R-squared of about 0.72 (RandomForest MAE 49.83, R-squared 0.716; GradientBoosting MAE 51.11, R-squared 0.714). Adding the process variables cuts the typical error by more than half and triples the explained variance.

[Figure: figures/model_comparison.png]

Figure 2: Held-out mean absolute error for both model families on both feature sets. The two feature sets differ far more than the two algorithms do; the process variables, not the choice of model, drive the improvement.

Two things are worth reading carefully here. First, the two algorithms perform almost identically within each feature set, so the gain is not a modeling trick; it comes entirely from the information the process variables carry. Second, the low application-time R-squared is itself a finding. It means that, at the moment of filing, review duration is largely unpredictable from the project's visible attributes, and most of what determines the wait happens during review rather than being baked into the application.

[Figure: figures/pred_application-time.png]

Figure 3: Predicted versus actual duration for the application-time model. The predictions bunch near the typical range and fall short on the longest permits, which is why the error is large for the right tail.

[Figure: figures/pred_mid-process.png]

Figure 4: Predicted versus actual duration for the mid-process model. With the process variables included, the predictions track the diagonal much more closely across the range.

The SHAP rankings explain what each model leans on. In the application-time model the dominant features are project scale: housing units added (mean absolute SHAP value 55.5) and log estimated cost (35.9) dwarf everything else, with tract demographics and permit type far behind. Scale, not location or category, is what the application-time model uses to guess duration.

[Figure: figures/shap_application-time.png]

Figure 5: SHAP feature importance for the application-time model (GradientBoosting). Project scale, measured by housing units and cost, dominates the forecast.

### RQ3: The cost of corrections and where they concentrate

Permits that go through at least two review cycles take a median of 102.5 days, against 39 days for permits approved on the first pass, so a permit that gets sent back spends roughly two more months in review, about 2.6 times as long. The corrections are not evenly spread across review types. Drainage reviews come back with corrections 91.5% of the time and Land Use 89.3%, against 30.9% for Addressing and 25.7% for City Light, and the chi-square test on independent permit-review-type pairs rejects independence between review type and corrections. The first cycle carries most of the correction burden: 59.6% of first-cycle steps require corrections, falling to 46.5% at cycle two and 35.5% by cycle five, so the back-and-forth is concentrated at the start of the process.

[Figure: figures/joined_cycle_correction_rate.png]

Figure 6: Share of review steps requiring corrections by review cycle. The first cycle carries most of the correction burden, and the rate declines as a permit survives into later cycles.

The SHAP values tie this statistical result to the model's behavior. In the mid-process model the two correction-related variables are by far the strongest predictors: days outside corrections (mean absolute SHAP value 73.9) and the number of review cycles (55.1) rank first and second, well ahead of housing units (15.6) and log cost (10.8). The same process variables that the statistical tests flag as associated with delay are exactly the variables the model relies on to predict it, which is a consistency check between the two approaches.

[Figure: figures/shap_mid-process.png]

Figure 7: SHAP feature importance for the mid-process model (RandomForest). The correction-related process variables dominate, confirming that they carry most of the predictive signal about delay.

## Impact and Limitations

The people who could use this analysis are permit applicants, who want a realistic expectation of how long review will take, and city staff, who want to know which stages to streamline. For an applicant, the application-time model gives a rough forecast at the moment of filing, and the stage decomposition shows that much of the total wait is not the city's hands-on review time but the cycles of correction and resubmission. For the city, the concentration of corrections in Drainage and Land Use reviews points to specific review types where clearer requirements up front could remove entire cycles.

The analysis also has clear limits on who it covers and how it should be used. It only describes the 33,794 permits with a usable duration, which means mostly Building and Demolition applications filed since 2018. Permits filed before the duration fields existed, and permit types that never enter plan review, are absent, so the findings say nothing about them. The model should not be used to judge any individual application, and it should never feed a decision about whether a particular permit gets approved; it predicts elapsed time, not outcomes, and using it to screen applications would be a category error.

There are biases worth naming. The duration fields were introduced partway through the period, so the sample over-represents recent years. Tract income and racial composition are used as neighborhood controls, and there is a real risk of reading too much into them: they stand in for many correlated things about a project and its location, and a model that leans on them can import existing patterns of where slower or more complex projects happen to cluster. Nothing here shows that a neighborhood's demographics cause slower review, and the income-quintile comparison in the EDA found no strong monotonic pattern, which is worth keeping in mind before drawing any neighborhood-level conclusion.

The deepest limitation is that this is observational work. The models and the tests measure association, not causation, so 'corrections are associated with longer review' is a statement about what the records show, not proof that cutting corrections would shorten review by the same amount. SHAP values describe how the model uses features, not why the world works that way. And because the target is heavily right-skewed, the models predict typical permits far better than the very long tail, so the reported errors understate how uncertain a forecast is for an unusually slow permit.

## Challenge Goals

All five challenge goals from the proposal are complete.

**Multiple Datasets.** Three datasets are loaded and joined: permits join to review steps on PermitNum, and permits join to census tracts through a spatial join on coordinates. Two of the research questions draw on more than one dataset, and the tract demographics feed directly into the models.

**Messy Data.** The raw files delivered comma-formatted numerics, two incompatible timestamp styles, rows with unterminated quotes, impossible negative durations, and census missing-value codes. Each was handled programmatically in data_processing.py, and the cleaning is covered by unit tests.

**Result Validity.** The claims rest on statistical tests rather than visual impression: Mann-Whitney U tests for the class and corrections comparisons, a Spearman correlation for the cycle count, and a chi-square test rebuilt on an independent unit after the row-level version failed its independence assumption. The predictive result is backed by 5-fold cross-validation with a held-out split, and the cross-validation spread is reported alongside the point estimates.

**Machine Learning.** We went past the decision-tree pipeline from class, training a RandomForestRegressor and a GradientBoostingRegressor for each of two feature sets and tuning them with grid search under cross-validation. The application-time versus mid-process split is the substantive modeling decision, and it is what keeps the forecast honest.

**New Library.** We learned SHAP, which is not covered in the course, to interpret the trained models. It answers two of the research questions: which features drive duration the most, and whether the correction-related process variables dominate the mid-process predictions.

## Work Plan Evaluation

The proposal budgeted 36 hours across seven tasks. The EDA tasks ran over their 15-hour allocation, mainly because a round of review feedback forced extra verification work: checking the missingness explanation against the data, rebuilding the chi-square test on an independent unit, and adding a direct duration comparison for the corrections question. The modeling stage was closer to estimate. Training and tuning the two model families took roughly the budgeted time, though grid search over two feature sets was slower in wall-clock terms than expected, and SHAP required subsampling to stay responsive. The report took longer than the 5 hours allocated, because the Results and Impact sections needed several passes to state the findings at the right level of confidence. Overall the plan's task breakdown held up, but the estimates were optimistic about how much time verification and careful writing take relative to first-pass analysis.

## Testing

We test the code with two assert-based programs, test_data_processing.py and test_modeling.py, which feed small hand-built inputs to the helpers and check exact outputs. The data tests cover comma-string conversion, both timestamp styles, the dropping of negative and missing durations, and the conversion of race counts to population shares after the spatial join. The modeling tests check that process variables appear only in the mid-process feature set, that the log cost is computed correctly, that the pipeline fits and predicts non-negative durations, and that a fixed random seed reproduces the same predictions. We test the helpers this way because every figure, metric, and SHAP value depends on them, so a bug there would silently corrupt the whole report. The tests run on inputs small enough to verify by hand, which keeps them fast and independent of the large raw files. On top of the unit tests, the printed summaries and the held-out metrics act as a sanity check against the raw data, and the predicted-versus-actual plots let us see where the models err rather than trusting a single number.

## Citations and Collaboration

Mark Wang and William Wang divided the work as described in the work plan: Mark handled data acquisition, cleaning, feature engineering, and the statistical tests, and William handled the modeling, the SHAP interpretation, and the visualizations. Beyond the team, we discussed the project with a roommate who works as a data analyst at a large technology company. He suggested the tract-level choropleth and the income-quintile comparison in the exploratory stage, and his review of a draft pushed us to verify the missingness explanation and to rebuild the chi-square test on an independent unit. The SHAP library documentation (https://shap.readthedocs.io) and the scikit-learn documentation (https://scikit-learn.org) were the references for the interpretation and modeling code. The datasets are the City of Seattle's Building Permits and Plan Review tables on data.seattle.gov and the U.S. Census Bureau's American Community Survey 5-year estimates.
