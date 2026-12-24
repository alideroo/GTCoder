## CTCoder

###

Upload your data to the 'datasets' folder and update data

### Train a GTCoder

```
from data import load_dataset
from eval_lib import TabDat
from gtcoder_train import GTCoderSynth
df, con, dis, label = load_dataset()
tab = TabDat(df, con, dis, label)
tr, te = tab.split()
s = GTCoderSynth(tab, epochs=300, batch=128)
s.fit(tr)
```

### Sampling from GTCoder

```
syn = s.sample(len(tr))
```

### Other usage methods

```
python run.py --dataset --epochs --max-rows --out
```

### Training through simulated data

```
python run_simulate.py --epochs --seed --simulations --out 
```

## Contact

If you have any questions, please contact rczpku@163.com.
