# 04. Control: give the model the cited articles

Written before the code. This is a control, not a change to the system.

## Question

When an answer is wrong, is it because search did not bring the right articles, or because the model fails even with them?

## Control

Same model and same instructions as the system. The five passages are the ones that carry the cited articles, chosen to cover as many of them as possible, and completed with the passages search returned. A question whose cited articles are in no passage keeps the searched context, so it scores the same in both runs. The count is reported.

## How to read it

Development split, article citation F1, question by question, control minus system:

- **0.15 or more:** search is still the main limit. Work on indexing.
- **0.05 or less:** better search would change little. Look at the model and the reference answers.
- **In between:** both matter.

## Result

Pending.
