import Value from "./value.js"

export default class Neuron{
    constructor(num_inputs){
        this.num_inputs = num_inputs
        this.w = this.init_w()
        this.b = new Value(this.random())
    }

    init_w(){
        const ret = []
        for(let i=0; i<this.num_inputs; i++){
            ret.push( new Value(this.random()) )
        }
        return ret
    }

    random(){
        // 0 <= x <= 1
        // -1 <= b <= 1
        return 1.0 - 2.0 * Math.random()
    }

    apply(x){
        // o = tanh(x1 * w1 + x2 * w2 + ... + b)
        let ret = new Value(0.0)
        for(let i = 0; i<this.num_inputs; i++){
            const k = x[i].mul(this.w[i]) 
            ret = ret.add(k)
        }
        ret = ret.add(this.b).tanh()
        return ret
    }
}
