# Federated Learning for Autonomous Vehicles

My B.Tech project. It explores how vehicles could train a shared model without sending their raw data to a central server.

This first version is a baseline: a small CNN trained on CIFAR-10 across at least two clients, using the Flower framework.

## How it works

1. The server sends the current model to each client.
2. Each client trains on its own machine.
3. The server averages the updates (FedAvg) and repeats for 3 rounds.

Only model weights are shared, never the images.

## Run it

```bash
pip install flwr torch torchvision
python server.py       # terminal 1
python client.py       # terminal 2
python client.py       # terminal 3
```

## Current limits

- Every client loads the full CIFAR-10 training set. Real federated data would be split between clients.
- Accuracy is measured on training data, so it isn't a fair test score yet.

## Next steps

- [ ] Split the data between clients, including uneven splits
- [ ] Evaluate on the CIFAR-10 test set
- [ ] Move to a driving dataset
