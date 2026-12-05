// Copyright (C) 2024 Hallvard Høyland Lavik

use crate::tensor;

/// Activation functions for neural networks.
pub enum Activation {
    ReLU,
    LeakyReLU,
    Sigmoid,
    Softmax,
    Tanh,
    Linear,
}

impl Activation {
    /// Returns the uniform initialization bound `limit` for `U(-limit, limit)`
    /// using He/Kaiming scaling for `ReLU`/`LeakyReLU` and Xavier/Glorot scaling otherwise.
    pub(crate) fn initialize(&self, fan_in: usize, fan_out: usize) -> f32 {
        match self {
            Activation::ReLU | Activation::LeakyReLU => (6.0 / fan_in.max(1) as f32).sqrt(),
            Activation::Sigmoid
            | Activation::Tanh
            | Activation::Softmax
            | Activation::Linear => (6.0 / (fan_in + fan_out).max(1) as f32).sqrt(),
        }
    }
}

/// Wrapper for the different activation functions.
#[derive(Clone)]
pub enum Function {
    ReLU(ReLU),
    LeakyReLU(LeakyReLU),
    Sigmoid(Sigmoid),
    Softmax(Softmax),
    Tanh(Tanh),
    Linear(Linear),
}

impl std::fmt::Display for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Function::ReLU(_) => write!(f, "ReLU"),
            Function::LeakyReLU(_) => write!(f, "LeakyReLU"),
            Function::Sigmoid(_) => write!(f, "Sigmoid"),
            Function::Softmax(_) => write!(f, "Softmax"),
            Function::Tanh(_) => write!(f, "Tanh"),
            Function::Linear(_) => write!(f, "Linear"),
        }
    }
}

/// Wrapper for the creation, forward, and backward methods of the activation functions.
impl Function {
    /// Creates an activation function based on the provided `Activation` variant.
    pub fn create(activation: &Activation) -> Self {
        match activation {
            Activation::ReLU => Function::ReLU(ReLU {}),
            Activation::LeakyReLU => Function::LeakyReLU(LeakyReLU { alpha: 0.01 }),
            Activation::Sigmoid => Function::Sigmoid(Sigmoid {}),
            Activation::Softmax => Function::Softmax(Softmax {}),
            Activation::Tanh => Function::Tanh(Tanh {}),
            Activation::Linear => Function::Linear(Linear {}),
        }
    }

    /// Applies the activation function to the input `tensor::Tensor` in the forward direction using the respective formula.
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of the output values.
    pub fn forward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match self {
            Function::ReLU(act) => act.forward(input),
            Function::LeakyReLU(act) => act.forward(input),
            Function::Sigmoid(act) => act.forward(input),
            Function::Softmax(act) => act.forward(input),
            Function::Tanh(act) => act.forward(input),
            Function::Linear(act) => act.forward(input),
        }
    }

    /// Applies the derivative of the activation function to the input `tensor::Tensor` in the backward direction using the derivative of the respective forward function.
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    /// * `upstream` - A `tensor::Tensor` of upstream gradient values. Used by Softmax.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of the output values.
    pub fn backward(&self, input: &tensor::Tensor, upstream: &tensor::Tensor) -> tensor::Tensor {
        match self {
            Function::ReLU(act) => act.backward(input),
            Function::LeakyReLU(act) => act.backward(input),
            Function::Sigmoid(act) => act.backward(input),
            Function::Softmax(act) => act.backward(input, upstream),
            Function::Tanh(act) => act.backward(input),
            Function::Linear(act) => act.backward(input),
        }
    }

    /// Computes the scaled local gradient `delta` as a 3D `Vec` for convolutional and deconvolutional layers.
    pub(crate) fn delta_triple(
        &self,
        gradient: &tensor::Tensor,
        output: &tensor::Tensor,
        outputs: &tensor::Shape,
        scale: f32,
    ) -> Vec<Vec<Vec<f32>>> {
        match self {
            Function::Softmax(_) => {
                let mut delta = self.backward(output, gradient);
                if scale != 1.0 {
                    delta.mul_scalar_inplace(scale);
                }
                delta.get_triple(outputs)
            }
            Function::Linear(_) => {
                let mut delta = gradient.get_triple(outputs);
                if scale != 1.0 {
                    for channel in &mut delta {
                        for row in channel {
                            for v in row {
                                *v *= scale;
                            }
                        }
                    }
                }
                delta
            }
            _ => {
                let derivative = self.backward(output, gradient).get_triple(outputs);
                let gradient = gradient.get_triple(outputs);
                tensor::hadamard3d(&gradient, &derivative, scale)
            }
        }
    }
}

/// Rectified Linear Unit (ReLU) activation function.
#[derive(Clone)]
pub struct ReLU {}

impl ReLU {
    /// Forward pass of the ReLU activation function.
    ///
    /// # Function
    ///
    /// * `f(x) = max(0, x)`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of output values.
    pub fn forward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(data.iter().map(|&v| v.max(0.0)));

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result.extend(row.iter().map(|&v| v.max(0.0)));
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }

    /// Backward pass of the ReLU activation function.
    ///
    /// # Function
    ///
    /// * `f'(x) = 1 if x > 0, 0 otherwise`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of the derivatives.
    pub fn backward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(data.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }));

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result.extend(row.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }));
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }
}

/// Leaky Rectified Linear Unit (LeakyReLU) activation function.
///
/// # Attributes
///
/// * `alpha` - The slope of the negative part of the function.
#[derive(Clone)]
pub struct LeakyReLU {
    alpha: f32,
}

impl LeakyReLU {
    /// Forward pass of the LeakyReLU activation function.
    ///
    /// # Function
    ///
    /// * `f(x) = x if x > 0, alpha * x otherwise`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of output values.
    pub fn forward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(
                    data.iter()
                        .map(|&v| if v > 0.0 { v } else { self.alpha * v }),
                );

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result.extend(
                            row.iter()
                                .map(|&v| if v > 0.0 { v } else { self.alpha * v }),
                        );
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }

    /// Backward pass of the LeakyReLU activation function.
    ///
    /// # Function
    ///
    /// * `f'(x) = 1 if x > 0, alpha otherwise`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of the derivatives.
    pub fn backward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(data.iter().map(|&v| if v > 0.0 { 1.0 } else { self.alpha }));

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result
                            .extend(row.iter().map(|&v| if v > 0.0 { 1.0 } else { self.alpha }));
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }
}

/// Sigmoid activation function.
#[derive(Clone)]
pub struct Sigmoid {}

impl Sigmoid {
    /// Forward pass of the Sigmoid activation function.
    ///
    /// # Function
    ///
    /// * `f(x) = 1 / (1 + e^(-x))`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of output values.
    pub fn forward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(data.iter().map(|&v| 1.0 / (1.0 + f32::exp(-v))));

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result.extend(row.iter().map(|&v| 1.0 / (1.0 + f32::exp(-v))));
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }

    /// Backward pass of the Sigmoid activation function.
    ///
    /// # Function
    ///
    /// * `f'(x) = f(x) * (1 - f(x))`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of the derivatives.
    pub fn backward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(data.iter().map(|&v| {
                    let y = 1.0 / (1.0 + f32::exp(-v));
                    y * (1.0 - y)
                }));

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result.extend(row.iter().map(|&v| {
                            let y = 1.0 / (1.0 + f32::exp(-v));
                            y * (1.0 - y)
                        }));
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }
}

/// Returns a borrowed slice for `Data::Single`, or flattens `Data::Triple` into an owned `Vec`.
fn flat_slice(tensor: &tensor::Tensor) -> std::borrow::Cow<'_, [f32]> {
    match &tensor.data {
        tensor::Data::Single(data) => std::borrow::Cow::Borrowed(data.as_slice()),
        tensor::Data::Triple(_) => std::borrow::Cow::Owned(tensor.get_flat()),
        _ => unimplemented!("Flatten not implemented for gradients"),
    }
}

/// Computes numerically stable softmax probabilities over a flat slice.
fn softmax_slice(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(x.len());
    let mut sum = 0.0f32;

    for &v in x {
        let exp = (v - max).exp();
        sum += exp;
        probs.push(exp);
    }

    for p in &mut probs {
        *p /= sum;
    }

    probs
}

/// Softmax activation function.
#[derive(Clone)]
pub struct Softmax {}

impl Softmax {
    pub fn forward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        let probs = softmax_slice(&flat_slice(input));
        tensor::Tensor::single(probs).reshape(input.shape.clone())
    }

    pub fn backward(&self, logits: &tensor::Tensor, upstream: &tensor::Tensor) -> tensor::Tensor {
        let mut probs = softmax_slice(&flat_slice(logits));
        let gradients = flat_slice(upstream);

        let scalar: f32 = probs
            .iter()
            .zip(gradients.iter())
            .map(|(pi, gi)| pi * gi)
            .sum();

        for (pi, &gi) in probs.iter_mut().zip(gradients.iter()) {
            *pi *= gi - scalar;
        }

        tensor::Tensor::single(probs).reshape(logits.shape.clone())
    }
}

/// Hyperbolic Tangent (Tanh) activation function.
#[derive(Clone)]
pub struct Tanh {}

impl Tanh {
    /// Forward pass of the Tanh activation function.
    ///
    /// # Function
    ///
    /// * `f(x) = x.tanh()`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of output values.
    pub fn forward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(data.iter().map(|&v| v.tanh()));

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result.extend(row.iter().map(|&v| v.tanh()));
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }

    /// Backward pass of the Tanh activation function.
    ///
    /// # Function
    ///
    /// * `f'(x) = 1 / cosh(x)^2`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of the derivatives.
    pub fn backward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        match &input.data {
            tensor::Data::Single(data) => {
                let length = data.len();
                let mut result = Vec::with_capacity(length);
                result.extend(data.iter().map(|&v| {
                    let c = v.cosh();
                    1.0 / (c * c)
                }));

                tensor::Tensor {
                    data: tensor::Data::Single(result),
                    shape: tensor::Shape::Single(length),
                }
            }
            tensor::Data::Triple(data) => {
                let channels = data.len();
                let height = data[0].len();
                let width = data[0][0].len();

                let mut result = Vec::with_capacity(channels);
                result.extend(data.iter().map(|channel| {
                    let mut channel_result = Vec::with_capacity(height);
                    channel_result.extend(channel.iter().map(|row| {
                        let mut row_result = Vec::with_capacity(width);
                        row_result.extend(row.iter().map(|&v| {
                            let c = v.cosh();
                            1.0 / (c * c)
                        }));
                        row_result
                    }));
                    channel_result
                }));

                tensor::Tensor {
                    data: tensor::Data::Triple(result),
                    shape: tensor::Shape::Triple(channels, height, width),
                }
            }
            _ => panic!("Invalid data type."),
        }
    }
}

/// Linear activation function.
#[derive(Clone)]
pub struct Linear {}

impl Linear {
    /// Forward pass of the Tanh activation function.
    ///
    /// # Function
    ///
    /// * `f(x) = x`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of output values.
    pub fn forward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        input.clone()
    }

    /// Backward pass of the Tanh activation function.
    ///
    /// # Function
    ///
    /// * `f'(x) = 1`
    ///
    /// # Arguments
    ///
    /// * `input` - A `tensor::Tensor` of input values.
    ///
    /// # Returns
    ///
    /// * A `tensor::Tensor` of the derivatives.
    pub fn backward(&self, input: &tensor::Tensor) -> tensor::Tensor {
        tensor::Tensor::ones(input.shape.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    fn create_test_tensor() -> Tensor {
        Tensor::single(vec![-2.0, -1.0, 0.0, 1.0, 2.0])
    }

    #[test]
    fn test_relu() {
        let relu = Function::create(&Activation::ReLU);
        let input = create_test_tensor();

        // Test forward
        let output = relu.forward(&input);
        let expected = vec![0.0, 0.0, 0.0, 1.0, 2.0];
        assert_eq!(output.get_flat(), expected);

        // Test backward
        let upstream = Tensor::single(vec![1.0; 5]);
        let grad_output = relu.backward(&input, &upstream);
        let expected = vec![0.0, 0.0, 0.0, 1.0, 1.0];
        assert_eq!(grad_output.get_flat(), expected);
    }

    #[test]
    fn test_leaky_relu() {
        let leaky_relu = Function::create(&Activation::LeakyReLU);
        let input = create_test_tensor();

        // Test forward
        let output = leaky_relu.forward(&input);
        let expected = vec![-0.02, -0.01, 0.0, 1.0, 2.0];
        for (a, b) in output.get_flat().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Test backward
        let upstream = Tensor::single(vec![1.0; 5]);
        let grad_output = leaky_relu.backward(&input, &upstream);
        let expected = vec![0.01, 0.01, 0.01, 1.0, 1.0];
        for (a, b) in grad_output.get_flat().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_sigmoid() {
        let sigmoid = Function::create(&Activation::Sigmoid);
        let input = create_test_tensor();

        // Test forward
        let output = sigmoid.forward(&input);
        let expected = vec![
            0.11920292202211755,
            0.2689414213699951,
            0.5,
            0.7310585786300049,
            0.8807970779778823,
        ];
        for (a, b) in output.get_flat().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Test backward
        let upstream = Tensor::single(vec![1.0; 5]);
        let grad_output = sigmoid.backward(&input, &upstream);
        let expected = vec![
            0.1049935854035065,
            0.19661193324148185,
            0.25,
            0.19661193324148185,
            0.10499358540350662,
        ];
        for (a, b) in grad_output.get_flat().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_softmax() {
        let softmax = Function::create(&Activation::Softmax);
        let input = create_test_tensor();

        // Test forward
        let output = softmax.forward(&input);
        let expected = vec![
            0.011656230956039605,
            0.03168492079612427,
            0.0861285444362687,
            0.23412165725273662,
            0.6364086465588308,
        ];
        for (a, b) in output.get_flat().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Test backward with non-uniform upstream gradient: p_i * (g_i - sum_j(p_j * g_j))
        let upstream = Tensor::single(vec![0.0, 0.0, 0.0, 0.0, 1.0]);
        let grad_output = softmax.backward(&input, &upstream);
        let dot = expected[4];
        let expected_grad: Vec<f32> = expected
            .iter()
            .enumerate()
            .map(|(i, &p)| p * ((if i == 4 { 1.0 } else { 0.0 }) - dot))
            .collect();
        for (a, b) in grad_output.get_flat().iter().zip(expected_grad.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_tanh() {
        let tanh = Function::create(&Activation::Tanh);
        let input = create_test_tensor();

        // Test forward
        let output = tanh.forward(&input);
        let expected = vec![
            -0.9640275800758169,
            -0.7615941559557649,
            0.0,
            0.7615941559557649,
            0.9640275800758169,
        ];
        for (a, b) in output.get_flat().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Test backward
        let upstream = Tensor::single(vec![1.0; 5]);
        let grad_output = tanh.backward(&input, &upstream);
        let expected = vec![
            0.07065082485316447,
            0.4199743416140261,
            1.0,
            0.4199743416140261,
            0.07065082485316447,
        ];
        for (a, b) in grad_output.get_flat().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_linear() {
        let linear = Function::create(&Activation::Linear);
        let input = create_test_tensor();

        // Test forward
        let output = linear.forward(&input);
        assert_eq!(output.get_flat(), input.get_flat());

        // Test backward
        let upstream = Tensor::single(vec![1.0; 5]);
        let grad_output = linear.backward(&input, &upstream);
        let expected = vec![1.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(grad_output.get_flat(), expected);
    }

    #[test]
    fn test_function_display() {
        assert_eq!(format!("{}", Function::create(&Activation::ReLU)), "ReLU");
        assert_eq!(
            format!("{}", Function::create(&Activation::LeakyReLU)),
            "LeakyReLU"
        );
        assert_eq!(
            format!("{}", Function::create(&Activation::Sigmoid)),
            "Sigmoid"
        );
        assert_eq!(
            format!("{}", Function::create(&Activation::Softmax)),
            "Softmax"
        );
        assert_eq!(format!("{}", Function::create(&Activation::Tanh)), "Tanh");
        assert_eq!(
            format!("{}", Function::create(&Activation::Linear)),
            "Linear"
        );
    }
}
