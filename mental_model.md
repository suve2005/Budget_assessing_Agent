# Problem Mental Model

## Core Principles

1. **Eligibility and constraints:** Before funding an ad, check whether its market, audience, and placement are eligible. Also check its spending limits.
2. **Evidence validation:** Only use evidence available by `as_of`. A/B tests can support a decision, but the agent must check whether their results are reliable and relevant.
3. **Creative analysis:** Compare the ad's content with the results of relevant A/B tests. Do not assume that a particular image or message caused better performance without supporting evidence.

## Mental Model

The agent must make an evidence-based decision about investing in advertisements. For each request, it must decide:
- Which advertisements to fund
- Where to run them
- How much budget to allocate to each advertisement
- How much budget to leave unallocated

It must also provide a short explanation and references to the evidence supporting its decision.

The decision depends on:
- The client's objective and secondary metric
- Historical advertising and performance data available before the `as_of` date
- Advertisement content
- Relevant A/B test results
- Campaign eligibility and spending constraints

## Execution & Validation Strategy

We must produce `output.csv`, which contains the answers for all requests in `marketing_requests.csv`. Before running the agent on the actual evaluation dataset, we should test it using `sample_marketing_requests.csv` and compare its results with `sample_output.csv`. Once the agent performs correctly on the sample data, we can run it on the full dataset.

## Key Guardrail

The agent should not spend the entire budget automatically. Leaving some money unallocated can be the correct decision when the available evidence does not justify further investment.
