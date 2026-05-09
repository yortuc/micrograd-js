import Layer from './layer.js';

export default class MLP{
    // num_in: number of input 
    // outs: each layer neuron counts
    // 
    //  Input.   Layer1.  LayerN
    // -------  -------- --------
    //  x1.        h11.     hN1
    //  x2.        h1m.     hNk
    //  ..
    //  xn
    constructor(num_in, outs){
        this.num_in = num_in
        this.outs = outs
        this.layers = []
        this.init_layers()
    }

    init_layers(){
        const inout_sizes = [this.num_in,  ...this.outs]

        for(let i=0; i < this.outs.length; i++){
            const input_size = inout_sizes[i]
            const output_size = inout_sizes[i + 1]
            const layer = new Layer(input_size, output_size)
            this.layers.push(layer)
        }
    }

    apply(x){
        // chain all the layers together
        this.layers.forEach(layer => {
            x = layer.apply(x)
        })
        return x
    }

    parameters(){
        let ret = []
        this.layers.forEach(l => {
            l.neurons.forEach(n => {
                ret = [...n.w, n.b, ...ret]
            })
        })
        return ret
    }
}