# Speaker Notes

Target length: about 4 minutes.

## Slide 1: Title

Open by saying this is a second version of the rule-discovery project, but on a different Kaggle dataset. The goal is to test whether the harness pattern generalizes beyond HTTP requests. Here the input is short natural-language text instead of structured web requests, so the harness has to change slightly.

## Slide 2: Dataset and Question

The dataset is the SMS Spam Collection from Kaggle. It has 5,572 short messages, with ham as the majority class and spam as the minority class. We use a stratified 80/20 split so both the rule harness and the ML baseline see the same evaluation data. The question is whether a compact deterministic rule set can get close to a traditional text classifier. Spam has repeated patterns, but those patterns are not as rigid as HTTP endpoint schemas.

## Slide 3: Modified Harness

The main change from the HTTP project is the scoring model. For HTTP requests, a single invalid endpoint field can be very strong evidence. For SMS, a word like "free" or "call" is not enough by itself. The harness therefore combines weak signals: prize language, phone numbers, money, urgency, and service-style lures. The agent proposes rule families, the deterministic evaluator scores them, and candidates are accepted only when they improve the split-level metrics.

## Slide 4: Rule Iterations

The curve shows where the gains came from. Seed lexical rules were precise but had poor recall because they mostly captured obvious spam. Contact-path rules were the biggest jump because spam often includes phone numbers, shortcodes, or reply instructions. Offer and lure templates added smaller gains by capturing promotions or service notifications. Scalar feature candidates were tested, but rejected because they did not improve the final score.

## Slide 5: Final Rule Set

The final rule set is conservative. It reaches 98.03 percent accuracy and has zero false positives on the held-out split. That means every message it marks as spam is actually spam in this test set. The tradeoff is recall: it misses 22 spam messages that do not contain enough strong evidence. This detector is better suited for high-confidence blocking or alerting than for catching every possible spam message.

## Slide 6: Traditional ML Comparison

The traditional baseline is a character TF-IDF logistic regression model. It performs slightly better overall, especially on recall. This is expected because TF-IDF can learn many small textual cues, including misspellings and phrasing that would be annoying to encode manually. The important comparison is that the rules are close while remaining transparent and deployable as simple checks. The ML model is stronger, but the rule harness explains why a message was flagged.

## Slide 7: Speed Comparison

The speed comparison separates deployment inference from training pipeline cost. The rules classify all 5,572 messages in about 0.160 seconds, and the test split in about 0.033 seconds. ML test inference is also fast at about 0.049 seconds, so the raw speed difference is not dramatic on this small dataset. The fit plus inference path is about 0.281 seconds. The broader point is deployment shape: the final harness output is not an LLM and not a dense classifier. It is a small deterministic rule set that could be ported into filters or policy engines.

## Slide 8: Takeaways

Close by emphasizing the middle ground. LLMs are useful during discovery because they help propose rule families and interpret errors. They do not need to sit in the runtime path. Traditional ML still wins on recall here, so this is not an argument that rules always beat models. The takeaway is narrower: for patterned security data, an LLM-guided harness can produce a compact and auditable detector that gets surprisingly close, while keeping inference simple.
