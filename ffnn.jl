using Statistics

α = 0.1 # This learning rate seems to work best for XOR problem

mutable struct Layer
    size::Int
    bias::AbstractVector
    postActivationOut::AbstractVector # Stored forward pass outputs
    preActivationOut::AbstractVector # pre-activation sum of prev weights
    weights::Matrix{Float64} # each neuron in the layer x each neuron in the prev layer
    activation::Function
    gradient::Function
end

struct Model
    layers::Vector{Layer}
    loss::Function
    gradient::Function
end

relu(x::Float64)::Float64 = max(0.0, x)
reluGrad(x::Float64)::Float64 = x > 0 ? 1.0 : 0.0

sigmoid(x::Float64) = 1.0 / (1.0 + exp(-x))
sigmoidGrad(x::Float64) = sigmoid(x) * (1.0 - sigmoid(x))

function forward(l::Layer, incomingVector::AbstractVector)
    # Mat multiply weights by incoming vector and add bias to get pre-activation outputs
    l.preActivationOut = l.weights * incomingVector + l.bias 

    # Apply activation
    l.postActivationOut = l.activation.(l.preActivationOut)
    return l.postActivationOut
end

function backward(l::Layer, prevOut::AbstractVector, incomingGradient::AbstractVector)::AbstractVector
    # Get change from getting the gradient of the forward pass and multiplying that with the incoming gradient
    δ = l.gradient.(l.preActivationOut).*incomingGradient

    # Update bias using Gradient Descent
    l.bias -= α * δ

    # Update weights using Gradient Descent and chain rule stuff
    l.weights -= α * δ * prevOut' # chain rule gets us this * prev.postActivationOut'
    
    # Return weights projected
    return l.weights' * δ
end

rss(real::AbstractVector, pred::AbstractVector) = sum((real.-pred).^2)
rssGrad(real::AbstractVector, pred::AbstractVector) = pred .- real

bce(real::AbstractVector, pred::AbstractVector) = sum(-(real .* log.(pred) .+ (1 .- real) .* log.(1 .- pred)))
bceGrad(real::AbstractVector, pred::AbstractVector) = pred .- real

function forward(m::Model, inputVector::Vector)
    out = forward(m.layers[1], inputVector)
    for i in 2:length(m.layers)
        out = forward(m.layers[i], out)
    end
    return out
end

function computeLoss(m::Model, datapointOutput)
    return m.loss(datapointOutput, m.layers[end].postActivationOut), m.gradient(datapointOutput, m.layers[end].postActivationOut)
end

function backward(m::Model, inputVector::AbstractVector, lossGrad::AbstractVector)
    grad = lossGrad
    if length(m.layers) > 1
        grad = backward(m.layers[end], m.layers[end-1].postActivationOut, grad)

        for i in length(m.layers)-1:2:-1
            grad = backward(m.layers[i], m.layers[i-1].postActivationOut, grad)
        end
    end
    backward(m.layers[1], inputVector, grad)
end

function train(m::Model, epochs::Int, trainSet::AbstractVector)
    for i in 1:epochs
        loss = []
        for (vec, real) in trainSet
            forward(m, vec)
            l, l_grad = computeLoss(m, real)
            push!(loss, l)
            backward(m, vec, l_grad)
        end

        if i %100 == 0
            println("loss: ", mean(loss))
        end
    end
end

function test(m::Model, testSet::AbstractVector)
    loss = []
    for (vec, real) in testSet
        pred = forward(m, vec)
        l = m.loss(real, pred)
        push!(loss, l)
    end
    return mean(loss)
end

function makeModel(layerSizes::Vector{Int}, activations::Vector{Function}, gradients::Vector{Function}, loss::Function, lossGrad::Function)
    layers = Vector{Layer}()
    for i in 2:length(layerSizes)
        push!(layers, Layer(
            layerSizes[i],
            zeros(Float64, layerSizes[i]),           # bias
            zeros(Float64, layerSizes[i]),           # postActivationOut
            zeros(Float64, layerSizes[i]),           # preActivationOut
            randn(Float64, layerSizes[i], layerSizes[i-1]) * sqrt(2.0 / layerSizes[i-1]), # He init
            activations[i-1],
            gradients[i-1]
        ))
    end
    return Model(layers, loss, lossGrad)
end

# XOR - Not linearly separable so neural net material
data = [
    (Float64[0, 0], Float64[0]),
    (Float64[0, 1], Float64[1]),
    (Float64[1, 0], Float64[1]),
    (Float64[1, 1], Float64[0])
]

m = makeModel(
    [2, 4, 1],
    [relu, sigmoid],
    [reluGrad, sigmoidGrad],
    bce, bceGrad
)

train(m, 1000, data)
test(m, data)

for (vec, real) in data
    pred = forward(m, vec)
    println("input: $vec, expected: $real, predicted: $pred")
end