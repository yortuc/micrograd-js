# micrograd-js

Reimplementing reverse-mode automatic differentiation from scratch, inspired by [micrograd](https://github.com/karpathy/micrograd/tree/master/micrograd).

## XOR example

```js
// multi-layer perceptron
const n = new MLP(2, [3, 3, 1])

// training set
const xs = [
    values([0, 0]),
    values([0, 1]),
    values([1, 0]),
    values([1, 1]),
]
// ground truth
const ys = values([0, 1, 1, 0])

// ... forward pass, backprop, update weights, repeat ...
// 200 epocs later, ypred=

    0.008197524664454994
    0.919929
    0.92731564
    0.01479658600
```