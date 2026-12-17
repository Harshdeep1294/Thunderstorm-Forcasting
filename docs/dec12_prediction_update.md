# Prediction input validation update — 12 December 2026

## Change made

The inference path now permits **intermittently missing numeric meteorological readings** in the seven-hour input window. The four exported Model v2 artifacts are end-to-end scikit-learn pipelines that contain a `SimpleImputer` fitted on the training split. Those already-fitted imputers are used at prediction time; no imputer or model is refitted during inference.

The system still rejects an input window when:

- the required hourly grid is incomplete;
- thunder-state observations are missing in the required seven-hour window;
- an entire required meteorological variable has no usable reading in that window;
- timestamps, schema, or meteorological value ranges are invalid.

## Why this is appropriate

Live METAR/ASOS feeds can omit individual fields in otherwise usable hourly observations. Rejecting every isolated missing numeric field prevented the already-exported imputer from doing its intended job. Allowing isolated gaps makes inference more tolerant without fabricating values manually or changing the trained model.

## Validation

- Added a test confirming that intermittent missing pressure readings can pass through the fitted inference imputer.
- Added a test confirming that an entirely absent meteorological variable is still rejected.
- Full test suite: **175 passed** in the packaging environment used for this update.
- The test environment emitted scikit-learn version warnings because the packaged estimators were created with scikit-learn 1.9.1 while the available test runtime used 1.8.0. The project's pinned `requirements.txt` specifies scikit-learn 1.9.1; use that environment when running the application locally.

## Research limitation

This change improves handling of missing input fields; it does not establish operational forecast validity. Open-Meteo remains a gridded-model domain-shift experiment, and IEM may still lack sufficient thunder-state or weather observations. The application must continue to display its research-prototype disclaimer.
