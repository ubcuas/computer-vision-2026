# Task 2 — Tag, Track, and Sample

Working team summary based on [AEAC CONOPS v1.1](sources/2027-AEAC-CONOPS-v1.1-2026-11-01.pdf), section 5.2.4, Tables 6–7 and Appendices D and F.

## Confirmed competition requirements

- The organizer provides separate search centers. The target-decoy search has a 25 m radius and the sample search has a 15 m radius. The target deer decoy has a brightly colored band on each leg.
- A standalone tracker can be attached by hook-and-loop fastener or dropped into the nearby box. The box method qualifies for tracking points and earns zero attachment points (Appendix F Q25). Only one tracker may be attached. It must weigh less than 250 g and fit within an 8 cm diameter sphere (Q3 and Q11).
- After placement, the UAV must move at least 100 m away horizontally and maintain that offset for the remainder of the window. A volunteer carries the tracker for a trajectory of up to five minutes. Submit the tracking CSV before the flight window ends. Appendix D specifies chronological ISO 8601 timestamps, latitude, and longitude in decimal degrees. The organizer interpolates between reports.
- The samples are on flat grass. Deliver an intact egg, a cylindrical dung core meeting Table 6, and at least four intact blue simulated droppings for the respective scores. The blue spheres are 1–3 cm in diameter. Deliver samples to the 32-inch blue pad at the flight line before the window ends. Multiple attempts are allowed, and delivered samples stay on the pad until the window ends.
- Table 7 awards up to 125 points. Attachment earns 10, tracking 30, sample returns 45, autonomy 30, and safe landing 10. Read Appendix F Q1 alongside Table 7 when defining the handoff to autonomous sample handling.

## Proposed CV work

1. **Target identification.** Reuse the deer detector to find candidates and test whether closer imagery reliably shows the leg bands. Include ordinary decoys and partial occlusion. Ask the payload team what visual reference its attachment method needs.
2. **Sample localization.** Collect footage of representative eggs, dung and blue spheres on grass. Measure detection recall and ground localization error by sample type, range and angle. Include empty grass to measure false alarms. Test the 1 cm end of the sphere range early.
3. **Integration.** Agree with payload and autonomy on coordinate frames, timestamps and allowable localization error. Confirm ownership of the trajectory log and CSV with tracking. Validate the proposed interface through recorded replay and a supervised field trial.

See the [open questions register](ambiguities.md).
