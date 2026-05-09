import Value from '../micrograd/value.js';
import MLP from '../micrograd/mlp.js';

// utils
export const print = (s) => console.log(s)
export const values = (arr) => arr.map(t => new Value(t))


// multi-layer perceptron
const n = new MLP(2, [3, 3, 1])

// training set
// XOR example
//      0 xor 0 = 0
//      0 xor 1 = 1
//      1 xor 0 = 1
//      1 xor 1 = 0
const xs = [
    values([0, 0]),
    values([0, 1]),
    values([1, 0]),
    values([1, 1]),
]
// ground truth
const ys = values([0, 1, 1, 0])

const epoch = (index) => {
    // forward pass
    const ypred = xs.map((x) => n.apply(x))

    // calculate loos in an auto differantable way
    let loss = new Value(0.0)
    for(let i=0; i < xs.length; i++){
        // loss += (ys[i].data - ypred[i][0].data)^2
        const diff = ys[i].sub(ypred[i][0])
        const diffSqr = diff.pow(new Value(2.0))
        loss = loss.add(diffSqr)
    }

    // reset grads
    n.parameters().forEach(p => p.grad = 0.0)

    // backward pass
    loss.backprop()

    // update optimizable parameters
    n.parameters().forEach(p => {
        p.data += -0.07 * p.grad
    })

    print(`Epoch: ${index} Loss = ${loss.data}`)
    return ypred
}

let ypred;

for(let i=0; i<200; i++){
    ypred = epoch(i)
}

print(ypred) // ~[0, 1, 1, 0]