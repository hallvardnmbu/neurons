// Copyright (C) 2024 Hallvard Høyland Lavik

use crate::{activation, tensor};

/// A dense layer.
///
/// # Attributes
///
/// * `inputs` - The number of inputs to the layer.
/// * `outputs` - The number of outputs from the layer.
/// * `loops` - The number of loops, i.e., feedback connections.
/// * `scale` - The scaling function of the loops. Default is `1.0 / x`.
/// * `weights` - The weights of the layer.
/// * `bias` - The bias of the layer.
/// * `activation` - The `activation::Function` of the layer.
/// * `dropout` - The dropout rate of the layer (when training).
/// * `training` - Whether the network is training.
#[derive(Clone)]
pub struct Dense {
    pub(crate) inputs: tensor::Shape,
    pub(crate) outputs: tensor::Shape,

    pub(crate) loops: f32,
    pub(crate) scale_factor: f32,

    pub(crate) weights: tensor::Tensor,
    pub(crate) bias: Option<tensor::Tensor>,

    pub(crate) activation: activation::Function,

    dropout: Option<f32>,
    pub(crate) training: bool,
}

impl std::fmt::Display for Dense {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Dense{} (\n", self.activation)?;
        write!(f, "\t\t\t{} -> {}\n", self.inputs, self.outputs)?;
        write!(f, "\t\t\tbias: {}\n", self.bias.is_some())?;
        if self.dropout.is_some() {
            write!(f, "\t\t\tdropout: {}\n", self.dropout.unwrap().to_string())?;
        }
        if self.loops > 1.0 {
            write!(
                f,
                "\t\t\tloops: {} (scaling factor: {})\n",
                self.loops,
                self.scale_factor
            )?;
        }
        write!(f, "\t\t)")?;
        Ok(())
    }
}

impl Dense {
    /// Creates a new dense layer with randomized weights and bias.
    ///
    /// # Arguments
    ///
    /// * `inputs` - The number of inputs to the layer.
    /// * `outputs` - The number of outputs from the layer.
    /// * `activation` - The `activation::Activation` function of the layer.
    /// * `bias` - Whether the layer should have a bias.
    /// * `dropout` - The dropout rate of the layer (when training).
    ///
    /// # Returns
    ///
    /// A new layer with random weights and bias with the given dimensions.
    pub fn create(
        inputs: tensor::Shape,
        outputs: tensor::Shape,
        activation: &activation::Activation,
        bias: bool,
        dropout: Option<f32>,
    ) -> Self {
        let (input, output) = match (&inputs, &outputs) {
            (tensor::Shape::Single(input), tensor::Shape::Single(output)) => (*input, *output),
            _ => panic!("Invalid input- and output shape."),
        };
        let limit = activation.initialize(input, output);
        Dense {
            inputs,
            outputs,
            loops: 1.0,
            scale_factor: 1.0,
            weights: tensor::Tensor::random(tensor::Shape::Double(output, input), -limit, limit),
            bias: match bias {
                true => Some(tensor::Tensor::random(
                    tensor::Shape::Single(output),
                    -1.0,
                    1.0,
                )),
                false => None,
            },
            activation: activation::Function::create(&activation),
            dropout,
            training: false,
        }
    }

    /// Extract the number of parameters in the layer.
    pub fn parameters(&self) -> usize {
        let (input, output) = match (&self.inputs, &self.outputs) {
            (tensor::Shape::Single(input), tensor::Shape::Single(output)) => (*input, *output),
            _ => panic!("Invalid input- and output shape."),
        };
        input * output + if self.bias.is_some() { output } else { 0 }
    }

    /// Applies the forward pass of the layer to the input `tensor::Tensor`.
    ///
    /// # Arguments
    ///
    /// * `x` - The input `tensor::Tensor` to the layer.
    ///
    /// # Returns
    ///
    /// The pre-activation and post-activation `tensor::Tensor`s of the layer.
    pub fn forward(&self, x: &tensor::Tensor) -> (tensor::Tensor, tensor::Tensor) {
        let mut pre = self.weights.dot(x);
        if let Some(bias) = &self.bias {
            pre.add_inplace(bias);
        }

        let mut post = self.activation.forward(&pre);

        // Apply dropout if the network is training.
        if self.training {
            if let Some(dropout) = self.dropout {
                post.dropout(dropout);
            }
        }

        (pre, post)
    }

    fn compute_delta(
        &self,
        gradient: &tensor::Tensor,
        output: &tensor::Tensor,
    ) -> tensor::Tensor {
        let owned_gradient;
        let gradient = match &gradient.shape {
            tensor::Shape::Single(_) => gradient,
            tensor::Shape::Triple(_, _, _) => {
                owned_gradient = gradient.flatten();
                &owned_gradient
            }
            _ => panic!("Invalid gradient shape."),
        };
        let scale = self.scale_factor;
        match self.activation {
            activation::Function::Softmax(_) => {
                let mut delta = self.activation.backward(output, gradient);
                if scale != 1.0 {
                    delta.mul_scalar_inplace(scale);
                }
                delta
            }
            activation::Function::Linear(_) => {
                let mut delta = gradient.clone();
                if scale != 1.0 {
                    delta.mul_scalar_inplace(scale);
                }
                delta
            }
            _ => {
                let mut delta = self.activation.backward(output, gradient);
                delta.hadamard(gradient, scale);
                delta
            }
        }
    }

    fn input_gradient(&self, delta: &[f32]) -> tensor::Tensor {
        let weights = match &self.weights.data {
            tensor::Data::Double(w) => w,
            _ => panic!("Invalid weights shape."),
        };
        let in_dim = match self.inputs {
            tensor::Shape::Single(n) => n,
            _ => panic!("Invalid input shape."),
        };
        let mut input_grad = vec![0.0_f32; in_dim];
        for (w_row, &d) in weights.iter().zip(delta.iter()) {
            for (ig, &w) in input_grad.iter_mut().zip(w_row.iter()) {
                *ig += d * w;
            }
        }
        tensor::Tensor::single(input_grad)
    }

    /// Applies the backward pass of the layer to the gradient vector.
    ///
    /// # Arguments
    ///
    /// * `gradient` - The gradient `tensor::Tensor` to the layer.
    /// * `input` - The input `tensor::Tensor` to the layer.
    /// * `output` - The output `tensor::Tensor` of the layer.
    ///
    /// # Returns
    ///
    /// The input-, weight- and bias gradient of the layer.
    pub fn backward(
        &self,
        gradient: &tensor::Tensor,
        input: &tensor::Tensor,
        output: &tensor::Tensor,
    ) -> (tensor::Tensor, tensor::Tensor, Option<tensor::Tensor>) {
        let delta = self.compute_delta(gradient, output);
        let delta_slice = match &delta.data {
            tensor::Data::Single(v) => v.as_slice(),
            _ => panic!("Invalid delta shape."),
        };
        let input_slice = match &input.data {
            tensor::Data::Single(v) => v.as_slice(),
            _ => panic!("Invalid input shape."),
        };

        let wg_data: Vec<Vec<f32>> = delta_slice
            .iter()
            .map(|&d| input_slice.iter().map(|&inp| d * inp).collect())
            .collect();
        let weight_gradient = tensor::Tensor {
            shape: self.weights.shape.clone(),
            data: tensor::Data::Double(wg_data),
        };
        let bias_gradient = self.bias.as_ref().map(|_| delta.clone());
        let input_gradient = self.input_gradient(delta_slice);

        (input_gradient, weight_gradient, bias_gradient)
    }

    /// Applies the backward pass of the layer, accumulating the weight and bias
    /// gradients into preallocated buffers and returning the input gradient.
    pub fn backward_into(
        &self,
        gradient: &tensor::Tensor,
        input: &tensor::Tensor,
        output: &tensor::Tensor,
        weight_grad_acc: &mut tensor::Tensor,
        bias_grad_acc: &mut Option<tensor::Tensor>,
    ) -> tensor::Tensor {
        let delta = self.compute_delta(gradient, output);
        let delta_slice = match &delta.data {
            tensor::Data::Single(v) => v.as_slice(),
            _ => panic!("Invalid delta shape."),
        };
        let input_slice = match &input.data {
            tensor::Data::Single(v) => v.as_slice(),
            _ => panic!("Invalid input shape."),
        };

        match &mut weight_grad_acc.data {
            tensor::Data::Double(wg_rows) => {
                for (wg_row, &d) in wg_rows.iter_mut().zip(delta_slice.iter()) {
                    for (wg, &inp) in wg_row.iter_mut().zip(input_slice.iter()) {
                        *wg += d * inp;
                    }
                }
            }
            _ => panic!("Invalid weight gradient shape."),
        }

        if let Some(bg) = bias_grad_acc {
            bg.add_inplace(&delta);
        }

        self.input_gradient(delta_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{activation::Activation, assert_eq_data, assert_eq_shape, tensor};

    #[test]
    fn test_create() {
        let dense = Dense::create(
            tensor::Shape::Single(3),
            tensor::Shape::Single(2),
            &Activation::Linear,
            true,
            Some(0.5),
        );

        assert_eq_shape!(dense.weights.shape, tensor::Shape::Double(2, 3));
        if let Some(bias) = &dense.bias {
            assert_eq_shape!(bias.shape, tensor::Shape::Single(2));
        }
        assert_eq!(dense.dropout, Some(0.5));
    }

    #[test]
    fn test_forward() {
        let mut dense = Dense::create(
            tensor::Shape::Single(3),
            tensor::Shape::Single(2),
            &Activation::Linear,
            true,
            Some(0.5),
        );
        dense.weights = tensor::Tensor::double(vec![vec![0.5, 0.5, 0.5], vec![0.5, 0.5, 0.5]]);
        dense.bias = Some(tensor::Tensor::single(vec![0.0, 0.0]));

        let input = tensor::Tensor::single(vec![1.0, 2.0, 3.0]);
        let (pre, post) = dense.forward(&input);

        assert_eq_data!(pre.data, tensor::Data::Single(vec![3.0, 3.0]));
        assert_eq_data!(post.data, tensor::Data::Single(vec![3.0, 3.0]));
    }

    #[test]
    fn test_backward() {
        let mut dense = Dense::create(
            tensor::Shape::Single(3),
            tensor::Shape::Single(2),
            &Activation::Linear,
            true,
            Some(0.5),
        );
        dense.weights = tensor::Tensor::double(vec![vec![0.5, 0.5, 0.5], vec![0.5, 0.5, 0.5]]);
        dense.bias = Some(tensor::Tensor::single(vec![0.0, 0.0]));

        let input = tensor::Tensor::single(vec![1.0, 2.0, 3.0]);
        let (_, post) = dense.forward(&input);
        let gradient = tensor::Tensor::single(vec![1.0, 1.0]);

        let (input_gradient, weight_gradient, bias_gradient) =
            dense.backward(&gradient, &input, &post);

        assert_eq_data!(
            input_gradient.data,
            tensor::Data::Single(vec![1.0, 1.0, 1.0])
        );
        assert_eq_data!(
            weight_gradient.data,
            tensor::Data::Double(vec![vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]])
        );
        if let Some(bias_gradient) = bias_gradient {
            assert_eq_data!(bias_gradient.data, tensor::Data::Single(vec![1.0, 1.0]));
        }
    }

    #[test]
    fn test_softmax_cross_entropy_backward_no_double_jacobian() {
        use crate::objective::{Function as ObjFunction, Objective};

        let mut dense = Dense::create(
            tensor::Shape::Single(2),
            tensor::Shape::Single(2),
            &Activation::Softmax,
            true,
            None,
        );
        // Set weights/bias so logits are strongly confident on wrong class 0 ([9.21, 0.0] -> p0 ≈ 0.9999, p1 ≈ 0.0001).
        dense.weights = tensor::Tensor::double(vec![vec![9.21034, 0.0], vec![0.0, 0.0]]);
        dense.bias = Some(tensor::Tensor::single(vec![0.0, 0.0]));

        let input = tensor::Tensor::single(vec![1.0, 0.0]);
        let (pre, post) = dense.forward(&input);
        let target = tensor::Tensor::single(vec![0.0, 1.0]);

        let ce = ObjFunction::create(Objective::CrossEntropy, None);
        let (_loss, upstream) = ce.loss(&post, &target);

        let (_input_grad, _weight_grad, bias_grad) = dense.backward(&upstream, &input, &pre);
        let delta = bias_grad.unwrap().get_flat();
        let probs = post.get_flat();

        // Logit gradient dL/dz must equal p - y (≈ [1.0, -1.0]), not the double-Softmax-Jacobian ~[-2e-4].
        for ((&d, &p), &y) in delta.iter().zip(probs.iter()).zip(target.get_flat().iter()) {
            assert!((d - (p - y)).abs() < 1e-4, "expected {}, got {}", p - y, d);
        }
        assert!(delta[1] < -0.99, "true class gradient underflowed/shrunk: {}", delta[1]);
    }

    #[test]
    fn test_backward_nonsymmetric_and_accumulate_into() {
        let mut dense = Dense::create(
            tensor::Shape::Single(3),
            tensor::Shape::Single(2),
            &Activation::Linear,
            true,
            None,
        );
        dense.weights = tensor::Tensor::double(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        dense.bias = Some(tensor::Tensor::single(vec![0.0, 0.0]));
        dense.scale_factor = 0.5;

        let samples = [
            (
                tensor::Tensor::single(vec![1.5, -0.5, 2.0]),
                tensor::Tensor::single(vec![2.0, -1.0]),
            ),
            (
                tensor::Tensor::single(vec![-1.0, 3.0, 0.5]),
                tensor::Tensor::single(vec![0.5, 4.0]),
            ),
        ];

        let mut expected_wg = tensor::Tensor::zeros(tensor::Shape::Double(2, 3));
        let mut expected_bg = tensor::Tensor::zeros(tensor::Shape::Single(2));
        let mut acc_wg = tensor::Tensor::zeros(tensor::Shape::Double(2, 3));
        let mut acc_bg = Some(tensor::Tensor::zeros(tensor::Shape::Single(2)));

        for (input, gradient) in &samples {
            let (_, post) = dense.forward(input);
            let (ig_ref, wg_ref, bg_ref) = dense.backward(gradient, input, &post);
            let ig_into =
                dense.backward_into(gradient, input, &post, &mut acc_wg, &mut acc_bg);

            assert_eq!(ig_into.data, ig_ref.data);
            expected_wg.add_inplace(&wg_ref);
            expected_bg.add_inplace(bg_ref.as_ref().unwrap());
        }

        assert_eq!(acc_wg.data, expected_wg.data);
        assert_eq!(acc_bg.unwrap().data, expected_bg.data);

        // Verify W^T * delta for sample 0: delta = 0.5 * [2.0, -1.0] = [1.0, -0.5]
        // W^T * [1.0, -0.5] = [1*1 - 0.5*4, 1*2 - 0.5*5, 1*3 - 0.5*6] = [-1.0, -0.5, 0.0]
        let (_, post0) = dense.forward(&samples[0].0);
        let (ig0, _, _) = dense.backward(&samples[0].1, &samples[0].0, &post0);
        assert_eq_data!(ig0.data, tensor::Data::Single(vec![-1.0, -0.5, 0.0]));
    }

    #[test]
    fn test_backward_into_no_bias() {
        let mut dense = Dense::create(
            tensor::Shape::Single(2),
            tensor::Shape::Single(2),
            &Activation::ReLU,
            false,
            None,
        );
        dense.weights = tensor::Tensor::double(vec![vec![1.0, -2.0], vec![3.0, 4.0]]);

        let input = tensor::Tensor::single(vec![2.0, 1.0]);
        let (pre, _) = dense.forward(&input);
        let gradient = tensor::Tensor::single(vec![1.0, -1.0]);

        let (ig_ref, wg_ref, bg_ref) = dense.backward(&gradient, &input, &pre);
        assert!(bg_ref.is_none());

        let mut acc_wg = tensor::Tensor::zeros(tensor::Shape::Double(2, 2));
        let mut acc_bg = None;
        let ig_into = dense.backward_into(&gradient, &input, &pre, &mut acc_wg, &mut acc_bg);

        assert!(acc_bg.is_none());
        assert_eq!(ig_into.data, ig_ref.data);
        assert_eq!(acc_wg.data, wg_ref.data);
    }
}
