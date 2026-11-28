# Source attribution

Data provider: **Elia Transmission Belgium SA**.

- [ODS133: Imbalance price per minute](https://opendata.elia.be/explore/dataset/ods133/)
- [ODS134: Imbalance prices per quarter-hour](https://opendata.elia.be/explore/dataset/ods134/)
- [ODS136: System imbalance forecast for the current quarter-hour](https://opendata.elia.be/explore/dataset/ods136/)
- [Forecast methodology](https://www.elia.be/-/media/project/elia/elia-site/grid-data/balancing/20220929_documentation-of-the-methodology-used-for-the-system-imbalance-forecasts.pdf)

Elia's [Open Data License](https://opendata.elia.be/pages/licence/) identifies the Creative Commons Attribution 4.0 International license, governed by Belgian law. The original provider retains its rights. The redistributed material includes 80 archived original response bodies and analytical transformations: UTC alignment, variable construction, validity screening, outcome matching, fitted predictions, selection indicators and aggregate results. Elia did not endorse the analysis. Source snapshot locators, row counts and response-body digests are supplied in `provenance/source_snapshots.csv`; a later download may differ from the retained snapshot.

License text: [CC BY 4.0](licenses/CC-BY-4.0.txt). Original analysis code: [MIT](licenses/MIT.txt). Numerical dependencies retain their respective licenses. The licensed detector source files are identified below.

## Released alert implementation

The two source files in extensions/scene_timing/vendor, time.js and triggers.js, are reproduced from guim31/gladys-imbalance-prices v1.0.0 under Apache License 2.0. The adjacent LICENSE and NOTICE.txt identify the upstream commit and the local display adapter. References to third-party reports and papers in the source ledger do not transfer their copyright.
