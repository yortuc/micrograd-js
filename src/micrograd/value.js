export default class Value{
    constructor(data, label, op, children) {
        this.data = data
        this.label = label || data
        this.children = children || []
        this.op = op
        this._backprop = () => {}
        this.grad = 0
    }

    add(other, label){
        const out = other.data + this.data
        const plabel = label || `${this.data} + ${other.data}`
        const ret = new Value(out, plabel , '+', [this, other])
        
        ret._backprop = () => {
            this.grad += 1.0 * ret.grad
            other.grad += 1.0 * ret.grad
            // console.log("add backprop = " + ret.grad)
        }
        return ret
    }

    sub(other, label){
        const out = other.data - this.data
        const plabel = label || `${this.data} - ${other.data}`
        const ret = new Value(out, plabel , '-', [this, other])
        
        ret._backprop = () => {
            this.grad += 1.0 * ret.grad
            other.grad += 1.0 * ret.grad
        }
        return ret
    }

    pow(other){
        // x ^ k
        const k = other.data
        const out = Math.pow(this.data, k)
        const ret = new Value(out, `${this.data} ^ ${k}`, 'pow', [this, other])

        ret._backprop = () => {
            this.grad += ret.grad * k * Math.pow(this.data, k-1)
            // console.log("pow backprop = " + ret.grad)
        }
        return ret
    }

    mul(other, label){
        const out = this.data * other.data
        const plabel = label || `${this.data} * ${other.data}`

        const ret = new Value(out, plabel, '*', [this, other])
        ret._backprop = () => {
            this.grad += other.data * ret.grad
            other.grad += this.data * ret.grad
        }
        return ret
    }

    div(other){
        // x / y = x * y^-1
        const x = other.pow(-1)
        ret = this.mul( other.pow( new Value(-1) ) )
        this.grad = other.data
        return ret
    }

    backprop(){
        // base case
        this.grad = 1.0

        // propagate respecting dependencies
        const deps = this.__topsort(this)

        // console.log(deps)
        
        deps.forEach(c => {
            c._backprop()
        })
    }

    draw(){
        let ret = ""
        ret += `${this.label}(${this.data})\n`

        this.children.forEach(c => {
            ret += `\t ${c.draw()}\n`
        });

        return ret
    }

    tanh(){
        const t = (Math.exp(2.0 * this.data) - 1) / (Math.exp(2.0 * this.data) + 1)
        const ret = new Value(t, `tanh(${this.data})`, 'tanh', [this])

        ret._backprop = () => {
            // d(tanh(x))/dx = 1 - x^2
            // local-derivative * output derivative : chain rule
            this.grad += (1 - t * t) * ret.grad
        }
        return ret
    }

    __topsort(n) {
      const result = []
      const visited = new Set()

      const visit = (node) => {
          if (visited.has(node)) return
          visited.add(node)
          node.children.forEach(c => visit(c))
          result.push(node)
      }

      visit(n)
      return result.reverse()
  }

}
