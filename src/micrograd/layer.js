import Neuron from './neuron.js';

export default class Layer{
    constructor(num_in, num_out){
        this.num_in = num_in
        this.num_out = num_out

        this.neurons = this.init_neurons()
    }

    init_neurons(){
        // create n_out number of neurons
        const ret = []
        for(let i = 0; i < this.num_out; i++){
            ret.push(new Neuron(this.num_in))
        }
        return ret
    }

    apply(x){
        // Input  Layer    Output
        // ----------------------
        //   x1.   n1.  ->  o1
        //   x2.   n2.  ->  o2
        //.  ...
        // return [o1, o2, ...]

        return this.neurons.map(n => n.apply(x))
    }
}