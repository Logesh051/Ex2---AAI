<H3>Enter Name: Logesh.N.A</H3>
<H3>Enter Register No: 212223240078</H3>
<H3>Experiment 2</H3>
<H3>Date 27.07.2026</H3>
<h1 align =center>Implementation of Exact Inference Method of Bayesian Network</h1>

## Aim:
To implement the inference Burglary P(B| j,⥗m) in alarm problem by using Variable Elimination method in Python.

## Algorithm:

Step 1: Define the Bayesian Network structure for alarm problem with 5 random variables, Burglary,Earthquake,John Call,Mary Call and Alarm.<br>
Step 2: Define the Conditional Probability Distributions (CPDs) for each variable using the TabularCPD class from the pgmpy library.<br>
Step 3: Add the CPDs to the network.<br>
Step 4: Initialize the inference engine using the VariableElimination class from the pgmpy library.<br>
Step 5: Define the evidence (observed variables) and query variables.<br>
Step 6: Perform exact inference using the defined evidence and query variables.<br>
Step 7: Print the results.<br>


## Program:

```python
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

model = DiscreteBayesianNetwork([
    ('Cloudy', 'Sprinkler'),
    ('Cloudy', 'Rain'),
    ('Sprinkler', 'WetGrass'),
    ('Rain', 'WetGrass')
])

model.add_cpds(
    TabularCPD('Cloudy', 2, [[0.5], [0.5]]),
    TabularCPD('Sprinkler', 2, [[0.5, 0.1], [0.5, 0.9]], evidence=['Cloudy'], evidence_card=[2]),
    TabularCPD('Rain', 2, [[0.8, 0.2], [0.2, 0.8]], evidence=['Cloudy'], evidence_card=[2]),
    TabularCPD('WetGrass', 2, [[0.99, 0.2, 0.1, 0.01], [0.01, 0.8, 0.9, 0.99]], evidence=['Sprinkler', 'Rain'], evidence_card=[2, 2])
)

infer = VariableElimination(model)
print(infer.query(['Rain'], evidence={'WetGrass': 1}))
```

### Output:

<img width="462" height="225" alt="image" src="https://github.com/user-attachments/assets/95534b1d-00e9-4cc9-a886-449d3fed4a00" />


### Result:

Thus, Bayesian Inference was successfully determined using the Variable Elimination Method.

