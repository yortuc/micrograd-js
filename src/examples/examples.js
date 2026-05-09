
function ex1(){
    // ----------------------------
    // Simple Example
    // ----------------------------

    let a = new Value(2.0, 'a')
    let b = new Value(-3.0, 'b')
    let e = new Value(1.0, 'e')
    let c = a.mul(b).add(e)

    c.backprop()

    print("dc/da = " + a.grad)
    print("dc/db = " + b.grad)
    print("dc/de = " + e.grad)
}

function ex2(){
    // ----------------------------
    // Example 2
    // ----------------------------

    a = new Value(2.0, 'a')
    b = new Value(-3.0, 'b')
    c = new Value(10.0, 'c')

    e = a.mul(b); e.label = 'e'
    d = e.add(c); d.label = 'd'
    f = new Value(-2.0, 'f')
    L = d.mul(f); L.label = 'L'; 

    L.backprop()

    print("dL/da = " + a.grad)
    print("dL/db = " + b.grad)
    print("dL/dc = " + c.grad)
    print("dL/dd = " + d.grad)
    print("dL/df = " + f.grad)
}

// ---------------------------
//         Perceptron
// ---------------------------
function nn1(){
    // input1 and input2
    x1 = new Value(2.0, 'x1')
    x2 = new Value(0.0, 'x2')
    w1 = new Value(-3.0, 'w1')
    w2 = new Value(1.0, 'w2')

    // bias of the neuron
    b = new Value(6.881373587, 'b')

    // Cell body raw; n = x1w1 + x2w2 + b
    const x1w1 = x1.mul(w1); x1w1.label = 'x1*w1';
    const x2w2 = x2.mul(w2); x2w2.label = 'x2*w2';
    const x1w1x2w2 = x1w1.add(x2w2); x1w1x2w2.label = 'x1*w1 + x2*w2';
    const n = x1w1x2w2.add(b); n.label = 'n'

    // apply activation function
    o = n.tanh(); o.label = 'o'

    o.backprop()

    print("do/dx1 = " + x1.grad)
    print("do/dw1 = " + w1.grad)
    print("do/dx2 = " + x2.grad)
    print("do/dw2 = " + w2.grad)
    print("do/dwb = " + b.grad)

}

function nn2(){
    const x = [new Value(2), new Value(4)]
    const n = new Neuron(2)
    print("Output = " + n.apply(x).data)
}

function nn3(){
    const x = [new Value(1), new Value(2)]
    const l = new Layer(2, 3)
    l.apply(x).forEach(o => print(o.data))
}
