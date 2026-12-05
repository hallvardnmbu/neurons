// Copyright (C) 2024 Hallvard Høyland Lavik

use crate::tensor;

/// The optimizer function.
#[derive(Clone)]
pub enum Optimizer {
    SGD(SGD),
    SGDM(SGDM),
    Adam(Adam),
    AdamW(AdamW),
    RMSprop(RMSprop),
}

impl std::fmt::Display for Optimizer {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match &self {
            Optimizer::SGD(structure) => {
                write!(f, "\t\tSGD (")?;
                write!(f, "learning rate: {} ", structure.learning_rate)?;
                write!(f, "decay: {}", structure.decay.unwrap_or(0.0))?;
                write!(f, ")")
            }
            Optimizer::SGDM(structure) => {
                write!(f, "\t\tSGDM (\n")?;
                write!(f, "\t\t\tlearning rate: {}\n", structure.learning_rate)?;
                write!(f, "\t\t\tmomentum: {}\n", structure.momentum)?;
                write!(f, "\t\t\tdampening: {}\n", structure.dampening)?;
                write!(f, "\t\t\tdecay: {}\n", structure.decay.unwrap_or(0.0))?;
                write!(f, "\t\t)")
            }
            Optimizer::Adam(structure) => {
                write!(f, "\t\tAdam (\n")?;
                write!(f, "\t\t\tlearning rate: {}\n", structure.learning_rate)?;
                write!(f, "\t\t\tbeta1: {}\n", structure.beta1)?;
                write!(f, "\t\t\tbeta2: {}\n", structure.beta2)?;
                write!(f, "\t\t\tdecay: {}\n", structure.decay.unwrap_or(0.0))?;
                write!(f, "\t\t\tepsilon: {}\n", structure.epsilon)?;
                write!(f, "\t\t)")
            }
            Optimizer::AdamW(structure) => {
                write!(f, "\t\tAdamW (\n")?;
                write!(f, "\t\t\tlearning rate: {}\n", structure.learning_rate)?;
                write!(f, "\t\t\tbeta1: {}\n", structure.beta1)?;
                write!(f, "\t\t\tbeta2: {}\n", structure.beta2)?;
                write!(f, "\t\t\tdecay: {}\n", structure.decay)?;
                write!(f, "\t\t\tepsilon: {}\n", structure.epsilon)?;
                write!(f, "\t\t)")
            }
            Optimizer::RMSprop(structure) => {
                write!(f, "\t\tRMSprop (\n")?;
                write!(f, "\t\t\tlearning rate: {}\n", structure.learning_rate)?;
                write!(f, "\t\t\talpha: {}\n", structure.alpha)?;
                write!(f, "\t\t\tepsilon: {}\n", structure.epsilon)?;
                write!(f, "\t\t\tdecay: {}\n", structure.decay.unwrap_or(0.0))?;
                write!(f, "\t\t\tmomentum: {}\n", structure.momentum.unwrap_or(0.0))?;
                write!(f, "\t\t\tcentered: {}\n", structure.centered)?;
                write!(f, "\t\t)")
            }
        }
    }
}

impl Optimizer {
    /// Updates the weights of the layer.
    ///
    /// # Arguments
    ///
    /// * `layer` - The layer of the network.
    /// * `filter` - The filter of the layer. Always 0 if the layer is not a convolutional layer.
    /// * `bias` - If the current values are the bias.
    /// * `stepnr` - The step number of the training process (epoch).
    /// * `values` - The weights of the layer (with optional bias stacked vertically).
    /// * `gradients` - The gradients of the layer (with optional bias stacked vertically).
    pub fn update(
        &mut self,
        layer: usize,
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        match self {
            Optimizer::SGD(sgd) => sgd.update(values, gradients),
            Optimizer::SGDM(sgdm) => sgdm.update(layer, filter, bias, stepnr, values, gradients),
            Optimizer::Adam(adam) => adam.update(layer, filter, bias, stepnr, values, gradients),
            Optimizer::AdamW(adamw) => adamw.update(layer, filter, bias, stepnr, values, gradients),
            Optimizer::RMSprop(rmsprop) => rmsprop.update(layer, filter, bias, values, gradients),
        }
    }

    pub fn validate(&mut self, vectors: Vec<Vec<Vec<tensor::Tensor>>>) {
        match self {
            Optimizer::SGD(ref mut parameters) => {
                if parameters.learning_rate == 0.0 {
                    parameters.learning_rate = 0.1;
                }
            }
            Optimizer::SGDM(ref mut parameters) => {
                if parameters.learning_rate == 0.0 {
                    parameters.learning_rate = 0.1;
                }
                if parameters.momentum == 0.0 {
                    parameters.momentum = 0.9;
                }
                parameters.velocity = vectors;
            }
            Optimizer::Adam(ref mut parameters) => {
                if parameters.learning_rate == 0.0 {
                    parameters.learning_rate = 0.001;
                }
                if parameters.beta1 == 0.0 {
                    parameters.beta1 = 0.9;
                }
                if parameters.beta2 == 0.0 {
                    parameters.beta2 = 0.999;
                }
                if parameters.epsilon == 0.0 {
                    parameters.epsilon = 1e-8;
                }

                parameters.velocity = vectors.clone();
                parameters.momentum = vectors;
            }
            Optimizer::AdamW(ref mut parameters) => {
                if parameters.learning_rate == 0.0 {
                    parameters.learning_rate = 0.001;
                }
                if parameters.beta1 == 0.0 {
                    parameters.beta1 = 0.9;
                }
                if parameters.beta2 == 0.0 {
                    parameters.beta2 = 0.999;
                }
                if parameters.epsilon == 0.0 {
                    parameters.epsilon = 1e-8;
                }

                parameters.velocity = vectors.clone();
                parameters.momentum = vectors;
            }
            Optimizer::RMSprop(ref mut parameters) => {
                if parameters.learning_rate == 0.0 {
                    parameters.learning_rate = 0.01;
                }
                if parameters.alpha == 0.0 {
                    parameters.alpha = 0.99;
                }
                if parameters.epsilon == 0.0 {
                    parameters.epsilon = 1e-8;
                }

                parameters.velocity = vectors.clone();
                parameters.gradient = vectors.clone();
                parameters.buffer = vectors;
            }
        };
    }

    /// Splits the optimizer into per-layer updaters so independent layers can be updated in parallel.
    pub(crate) fn layer_updaters(&mut self, num_layers: usize) -> Vec<LayerOptimizer<'_>> {
        match self {
            Optimizer::SGD(sgd) => (0..num_layers).map(|_| LayerOptimizer::SGD(sgd)).collect(),
            Optimizer::SGDM(sgdm) => sgdm
                .velocity
                .iter_mut()
                .map(|velocity| LayerOptimizer::SGDM {
                    learning_rate: sgdm.learning_rate,
                    momentum: sgdm.momentum,
                    dampening: sgdm.dampening,
                    decay: sgdm.decay,
                    velocity,
                })
                .collect(),
            Optimizer::Adam(adam) => adam
                .momentum
                .iter_mut()
                .zip(adam.velocity.iter_mut())
                .map(|(momentum, velocity)| LayerOptimizer::Adam {
                    learning_rate: adam.learning_rate,
                    beta1: adam.beta1,
                    beta2: adam.beta2,
                    epsilon: adam.epsilon,
                    decay: adam.decay,
                    momentum,
                    velocity,
                })
                .collect(),
            Optimizer::AdamW(adamw) => adamw
                .momentum
                .iter_mut()
                .zip(adamw.velocity.iter_mut())
                .map(|(momentum, velocity)| LayerOptimizer::AdamW {
                    learning_rate: adamw.learning_rate,
                    beta1: adamw.beta1,
                    beta2: adamw.beta2,
                    epsilon: adamw.epsilon,
                    decay: adamw.decay,
                    momentum,
                    velocity,
                })
                .collect(),
            Optimizer::RMSprop(rmsprop) => rmsprop
                .velocity
                .iter_mut()
                .zip(rmsprop.gradient.iter_mut())
                .zip(rmsprop.buffer.iter_mut())
                .map(|((velocity, gradient), buffer)| LayerOptimizer::RMSprop {
                    learning_rate: rmsprop.learning_rate,
                    alpha: rmsprop.alpha,
                    epsilon: rmsprop.epsilon,
                    decay: rmsprop.decay,
                    momentum: rmsprop.momentum,
                    centered: rmsprop.centered,
                    velocity,
                    gradient,
                    buffer,
                })
                .collect(),
        }
    }
}

/// Per-layer mutable view into an [`Optimizer`] for parallel layer updates.
pub(crate) enum LayerOptimizer<'a> {
    SGD(&'a SGD),
    SGDM {
        learning_rate: f32,
        momentum: f32,
        dampening: f32,
        decay: Option<f32>,
        velocity: &'a mut [Vec<tensor::Tensor>],
    },
    Adam {
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: Option<f32>,
        momentum: &'a mut [Vec<tensor::Tensor>],
        velocity: &'a mut [Vec<tensor::Tensor>],
    },
    AdamW {
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: f32,
        momentum: &'a mut [Vec<tensor::Tensor>],
        velocity: &'a mut [Vec<tensor::Tensor>],
    },
    RMSprop {
        learning_rate: f32,
        alpha: f32,
        epsilon: f32,
        decay: Option<f32>,
        momentum: Option<f32>,
        centered: bool,
        velocity: &'a mut [Vec<tensor::Tensor>],
        gradient: &'a mut [Vec<tensor::Tensor>],
        buffer: &'a mut [Vec<tensor::Tensor>],
    },
}

impl LayerOptimizer<'_> {
    /// Updates a single parameter tensor for this layer.
    pub(crate) fn update(
        &mut self,
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        match self {
            LayerOptimizer::SGD(sgd) => sgd.update_layer(values, gradients),
            LayerOptimizer::SGDM {
                learning_rate,
                momentum,
                dampening,
                decay,
                velocity,
            } => SGDM::update_layer(
                *learning_rate,
                *momentum,
                *dampening,
                *decay,
                velocity,
                filter,
                bias,
                stepnr,
                values,
                gradients,
            ),
            LayerOptimizer::Adam {
                learning_rate,
                beta1,
                beta2,
                epsilon,
                decay,
                momentum,
                velocity,
            } => Adam::update_layer(
                *learning_rate,
                *beta1,
                *beta2,
                *epsilon,
                *decay,
                momentum,
                velocity,
                filter,
                bias,
                stepnr,
                values,
                gradients,
            ),
            LayerOptimizer::AdamW {
                learning_rate,
                beta1,
                beta2,
                epsilon,
                decay,
                momentum,
                velocity,
            } => AdamW::update_layer(
                *learning_rate,
                *beta1,
                *beta2,
                *epsilon,
                *decay,
                momentum,
                velocity,
                filter,
                bias,
                stepnr,
                values,
                gradients,
            ),
            LayerOptimizer::RMSprop {
                learning_rate,
                alpha,
                epsilon,
                decay,
                momentum,
                centered,
                velocity,
                gradient,
                buffer,
            } => RMSprop::update_layer(
                *learning_rate,
                *alpha,
                *epsilon,
                *decay,
                *momentum,
                *centered,
                velocity,
                gradient,
                buffer,
                filter,
                bias,
                values,
                gradients,
            ),
        }
    }
}

/// Stochastic gradient descent optimizer.
///
/// # Attributes
///
/// * `learning_rate` - The learning rate of the optimizer.
/// * `decay` - The decay of the optimizer.
#[derive(Clone)]
pub struct SGD {
    learning_rate: f32,
    decay: Option<f32>,
}

impl SGD {
    /// Creates a new stochastic gradient descent optimizer.
    ///
    /// # Default values
    ///
    /// * `learning_rate` - 0.001
    /// * `decay` - None
    pub fn create(learning_rate: f32, decay: Option<f32>) -> Optimizer {
        Optimizer::SGD(SGD {
            learning_rate,
            decay,
        })
    }

    /// Updates the weights of the layer.
    ///
    /// # Function
    ///
    /// * If `decay` is `Some`, then `gradients += decay * weights (values)`
    /// * `weights (values) -= learning_rate * gradients`
    ///
    /// # Arguments
    ///
    /// * `values` - The weights of the layer (with optional bias stacked vertically).
    /// * `gradients` - The gradients of the layer (with optional bias stacked vertically).
    pub fn update(&mut self, values: &mut tensor::Tensor, gradients: &mut tensor::Tensor) {
        self.update_layer(values, gradients);
    }

    pub(crate) fn update_layer(&self, values: &mut tensor::Tensor, gradients: &mut tensor::Tensor) {
        match (&mut values.data, &mut gradients.data) {
            (tensor::Data::Single(weights), tensor::Data::Single(gradients)) => (0..weights.len())
                .for_each(|i| {
                    if let Some(decay) = self.decay {
                        gradients[i] += decay * weights[i];
                    }
                    weights[i] -= self.learning_rate * gradients[i];
                }),
            (tensor::Data::Double(weights), tensor::Data::Double(gradients)) => (0..weights.len())
                .for_each(|i| {
                    for j in 0..weights[i].len() {
                        if let Some(decay) = self.decay {
                            gradients[i][j] += decay * weights[i][j];
                        }
                        weights[i][j] -= self.learning_rate * gradients[i][j];
                    }
                }),
            (tensor::Data::Triple(weights), tensor::Data::Triple(gradients)) => (0..weights.len())
                .for_each(|i| {
                    for j in 0..weights[i].len() {
                        for k in 0..weights[i][j].len() {
                            if let Some(decay) = self.decay {
                                gradients[i][j][k] += decay * weights[i][j][k];
                            }
                            weights[i][j][k] -= self.learning_rate * gradients[i][j][k];
                        }
                    }
                }),
            _ => panic!("Inconsistent shapes!"),
        };
    }
}

/// Stochastic gradient descent with momentum optimizer.
///
/// # Attributes
///
/// * `learning_rate` - The learning rate of the optimizer.
/// * `momentum` - The momentum of the optimizer.
/// * `dampening` - The dampening of the optimizer.
/// * `decay` - The decay of the optimizer.
/// * `velocity` - The velocity of the optimizer.
#[derive(Clone)]
pub struct SGDM {
    learning_rate: f32,
    momentum: f32,
    dampening: f32,
    decay: Option<f32>,

    velocity: Vec<Vec<Vec<tensor::Tensor>>>,
}

impl SGDM {
    /// Creates a new stochastic gradient descent optimizer with momentum.
    ///
    /// # Default values
    ///
    /// * `learning_rate` - 0.001
    /// * `momentum` - 0
    /// * `dampening` - 0
    /// * `decay` - None
    pub fn create(
        learning_rate: f32,
        momentum: f32,
        dampening: f32,
        decay: Option<f32>,
    ) -> Optimizer {
        Optimizer::SGDM(SGDM {
            learning_rate,
            momentum,
            dampening,
            decay,
            velocity: Vec::new(),
        })
    }

    /// Updates the weights of the layer. [Source.](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html)
    ///
    /// # Function
    ///
    /// * If `decay` is `Some`, then `gradients += decay * weights (values)`
    /// * If `stepsize > 1`: `velocity = momentum * velocity + (1 - dampening) * gradients`
    /// * Else: `velocity = gradients`
    /// * `gradients = velocity`
    /// * `weights (values) -= learning_rate * gradients`
    ///
    /// # Arguments
    ///
    /// * `layer` - The layer of the network.
    /// * `filter` - The filter of the layer. Always 0 if the layer is not a convolutional layer.
    /// * `bias` - If the current values are the bias.
    /// * `stepnr` - The step number of the training process (epoch).
    /// * `values` - The weights of the layer.
    /// * `gradients` - The gradients of the layer.
    pub fn update(
        &mut self,
        layer: usize,
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        Self::update_layer(
            self.learning_rate,
            self.momentum,
            self.dampening,
            self.decay,
            &mut self.velocity[layer],
            filter,
            bias,
            stepnr,
            values,
            gradients,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_layer(
        learning_rate: f32,
        momentum: f32,
        dampening: f32,
        decay: Option<f32>,
        velocity_layer: &mut [Vec<tensor::Tensor>],
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        match (
            &mut values.data,
            &mut gradients.data,
            &mut velocity_layer[filter][bias as usize].data,
        ) {
            (
                tensor::Data::Single(weights),
                tensor::Data::Single(gradients),
                tensor::Data::Single(velocity),
            ) => (0..weights.len()).for_each(|i| {
                if let Some(decay) = decay {
                    gradients[i] += decay * weights[i];
                }
                if stepnr > 1 && momentum != 0.0 {
                    velocity[i] = velocity[i] * momentum + (1.0 - dampening) * gradients[i];
                    gradients[i] = velocity[i];
                } else {
                    velocity[i] = gradients[i];
                }
                weights[i] -= learning_rate * gradients[i];
            }),
            (
                tensor::Data::Double(weights),
                tensor::Data::Double(gradients),
                tensor::Data::Double(velocity),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    if let Some(decay) = decay {
                        gradients[i][j] += decay * weights[i][j];
                    }
                    if stepnr > 1 && momentum != 0.0 {
                        velocity[i][j] =
                            velocity[i][j] * momentum + (1.0 - dampening) * gradients[i][j];
                        gradients[i][j] = velocity[i][j];
                    } else {
                        velocity[i][j] = gradients[i][j];
                    }
                    weights[i][j] -= learning_rate * gradients[i][j];
                }
            }),
            (
                tensor::Data::Triple(weights),
                tensor::Data::Triple(gradients),
                tensor::Data::Triple(velocity),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    for k in 0..weights[i][j].len() {
                        if let Some(decay) = decay {
                            gradients[i][j][k] += decay * weights[i][j][k];
                        }
                        if stepnr > 1 && momentum != 0.0 {
                            velocity[i][j][k] = velocity[i][j][k] * momentum
                                + (1.0 - dampening) * gradients[i][j][k];
                            gradients[i][j][k] = velocity[i][j][k];
                        } else {
                            velocity[i][j][k] = gradients[i][j][k];
                        }
                        weights[i][j][k] -= learning_rate * gradients[i][j][k];
                    }
                }
            }),
            _ => panic!("Inconsistent shapes!"),
        };
    }
}

/// Adam optimizer.
///
/// # Attributes
///
/// * `learning_rate` - The learning rate of the optimizer.
/// * `beta1` - The beta1 of the optimizer.
/// * `beta2` - The beta2 of the optimizer.
/// * `epsilon` - The epsilon of the optimizer.
/// * `decay` - The decay of the optimizer.
/// * `velocity` - The velocity of the optimizer.
/// * `momentum` - The momentum of the optimizer.
#[derive(Clone)]
pub struct Adam {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    decay: Option<f32>,

    velocity: Vec<Vec<Vec<tensor::Tensor>>>,
    momentum: Vec<Vec<Vec<tensor::Tensor>>>,
}

impl Adam {
    /// Creates a new Adam optimizer.
    ///
    /// # Default values
    ///
    /// * `learning_rate` - 0.001
    /// * `beta1` - 0.9
    /// * `beta2` - 0.999
    /// * `epsilon` - 1e-8
    /// * `decay` - None
    pub fn create(
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: Option<f32>,
    ) -> Optimizer {
        Optimizer::Adam(Adam {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            decay,
            velocity: Vec::new(),
            momentum: Vec::new(),
        })
    }

    /// Updates the weights of the layer. [Source.](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html)
    ///
    /// # Function
    ///
    /// * If `decay` is `Some`, then `gradients += decay * weights (values)`
    /// * `momentum = beta1 * momentum + (1 - beta1) * gradients`
    /// * `velocity = beta2 * velocity + (1 - beta2) * gradients^2`
    /// * `m = momentum / (1 - beta1^stepnr)`
    /// * `v = velocity / (1 - beta2^stepnr)`
    /// * `weights (values) -= learning_rate * m / (v.sqrt() + epsilon)`
    ///
    /// # Arguments
    ///
    /// * `layer` - The layer of the network.
    /// * `filter` - The filter of the layer. Always 0 if the layer is not a convolutional layer.
    /// * `bias` - If the current values are the bias.
    /// * `stepnr` - The step number of the optimizer.
    /// * `values` - The weights of the layer.
    /// * `gradients` - The gradients of the layer.
    pub fn update(
        &mut self,
        layer: usize,
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        Self::update_layer(
            self.learning_rate,
            self.beta1,
            self.beta2,
            self.epsilon,
            self.decay,
            &mut self.momentum[layer],
            &mut self.velocity[layer],
            filter,
            bias,
            stepnr,
            values,
            gradients,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_layer(
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: Option<f32>,
        momentum_layer: &mut [Vec<tensor::Tensor>],
        velocity_layer: &mut [Vec<tensor::Tensor>],
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        let one_minus_beta1 = 1.0 - beta1;
        let one_minus_beta2 = 1.0 - beta2;

        let inv_bc1 = 1.0 / (1.0 - beta1.powi(stepnr));
        let inv_bc2 = 1.0 / (1.0 - beta2.powi(stepnr));

        match (
            &mut values.data,
            &mut gradients.data,
            &mut momentum_layer[filter][bias as usize].data,
            &mut velocity_layer[filter][bias as usize].data,
        ) {
            (
                tensor::Data::Single(weights),
                tensor::Data::Single(gradients),
                tensor::Data::Single(momentum),
                tensor::Data::Single(velocity),
            ) => (0..weights.len()).for_each(|i| {
                if let Some(decay) = decay {
                    gradients[i] += decay * weights[i];
                }
                let gradient = gradients[i];
                momentum[i] = momentum[i] * beta1 + gradient * one_minus_beta1;
                velocity[i] = velocity[i] * beta2 + gradient * gradient * one_minus_beta2;
                let m = momentum[i] * inv_bc1;
                let v = velocity[i] * inv_bc2;
                weights[i] -= learning_rate * m / (v.sqrt() + epsilon);
            }),
            (
                tensor::Data::Double(weights),
                tensor::Data::Double(gradients),
                tensor::Data::Double(momentum),
                tensor::Data::Double(velocity),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    if let Some(decay) = decay {
                        gradients[i][j] += decay * weights[i][j];
                    }
                    let gradient = gradients[i][j];
                    momentum[i][j] = momentum[i][j] * beta1 + gradient * one_minus_beta1;
                    velocity[i][j] =
                        velocity[i][j] * beta2 + gradient * gradient * one_minus_beta2;
                    let m = momentum[i][j] * inv_bc1;
                    let v = velocity[i][j] * inv_bc2;
                    weights[i][j] -= learning_rate * m / (v.sqrt() + epsilon);
                }
            }),
            (
                tensor::Data::Triple(weights),
                tensor::Data::Triple(gradients),
                tensor::Data::Triple(momentum),
                tensor::Data::Triple(velocity),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    for k in 0..weights[i][j].len() {
                        if let Some(decay) = decay {
                            gradients[i][j][k] += decay * weights[i][j][k];
                        }
                        let gradient = gradients[i][j][k];
                        momentum[i][j][k] =
                            momentum[i][j][k] * beta1 + gradient * one_minus_beta1;
                        velocity[i][j][k] = velocity[i][j][k] * beta2
                            + gradient * gradient * one_minus_beta2;
                        let m = momentum[i][j][k] * inv_bc1;
                        let v = velocity[i][j][k] * inv_bc2;
                        weights[i][j][k] -= learning_rate * m / (v.sqrt() + epsilon);
                    }
                }
            }),
            _ => panic!("Inconsistent shapes!"),
        };
    }
}

/// AdamW optimizer.
///
/// # Attributes
///
/// * `learning_rate` - The learning rate of the optimizer.
/// * `beta1` - The beta1 of the optimizer.
/// * `beta2` - The beta2 of the optimizer.
/// * `epsilon` - The epsilon of the optimizer.
/// * `decay` - The decay of the optimizer.
/// * `velocity` - The velocity of the optimizer.
/// * `momentum` - The momentum of the optimizer.
#[derive(Clone)]
pub struct AdamW {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    decay: f32,

    velocity: Vec<Vec<Vec<tensor::Tensor>>>,
    momentum: Vec<Vec<Vec<tensor::Tensor>>>,
}

impl AdamW {
    /// Creates a new AdamW optimizer.
    ///
    /// # Default values
    ///
    /// * `learning_rate` - 0.001
    /// * `beta1` - 0.9
    /// * `beta2` - 0.999
    /// * `epsilon` - 1e-8
    /// * `decay` - 0.01
    pub fn create(
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: f32,
    ) -> Optimizer {
        Optimizer::AdamW(AdamW {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            decay,
            velocity: Vec::new(),
            momentum: Vec::new(),
        })
    }

    /// Updates the weights of the layer. [Source.](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
    ///
    /// # Function
    ///
    /// * `weights (values) -= learning_rate * decay * values`
    /// * `momentum = beta1 * momentum + (1 - beta1) * gradients`
    /// * `velocity = beta2 * velocity + (1 - beta2) * gradients^2`
    /// * `m = momentum / (1 - beta1^stepnr)`
    /// * `v = velocity / (1 - beta2^stepnr)`
    /// * `weights (values) -= learning_rate * m / (v.sqrt() + epsilon)`
    ///
    /// # Arguments
    ///
    /// * `layer` - The layer of the network.
    /// * `filter` - The filter of the layer. Always 0 if the layer is not a convolutional layer.
    /// * `bias` - The bias of the layer.
    /// * `stepnr` - The step number of the optimizer.
    /// * `values` - The weights of the layer.
    /// * `gradients` - The gradients of the layer.
    pub fn update(
        &mut self,
        layer: usize,
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        Self::update_layer(
            self.learning_rate,
            self.beta1,
            self.beta2,
            self.epsilon,
            self.decay,
            &mut self.momentum[layer],
            &mut self.velocity[layer],
            filter,
            bias,
            stepnr,
            values,
            gradients,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_layer(
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: f32,
        momentum_layer: &mut [Vec<tensor::Tensor>],
        velocity_layer: &mut [Vec<tensor::Tensor>],
        filter: usize,
        bias: bool,
        stepnr: i32,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        let lr_decay = learning_rate * decay;

        let one_minus_beta1 = 1.0 - beta1;
        let one_minus_beta2 = 1.0 - beta2;

        let inv_bc1 = 1.0 / (1.0 - beta1.powi(stepnr));
        let inv_bc2 = 1.0 / (1.0 - beta2.powi(stepnr));

        match (
            &mut values.data,
            &mut gradients.data,
            &mut momentum_layer[filter][bias as usize].data,
            &mut velocity_layer[filter][bias as usize].data,
        ) {
            (
                tensor::Data::Single(weights),
                tensor::Data::Single(gradients),
                tensor::Data::Single(momentum),
                tensor::Data::Single(velocity),
            ) => (0..weights.len()).for_each(|i| {
                weights[i] -= lr_decay * weights[i];
                let gradient = gradients[i];
                momentum[i] = momentum[i] * beta1 + gradient * one_minus_beta1;
                velocity[i] = velocity[i] * beta2 + gradient * gradient * one_minus_beta2;
                let m = momentum[i] * inv_bc1;
                let v = velocity[i] * inv_bc2;
                weights[i] -= learning_rate * m / (v.sqrt() + epsilon);
            }),
            (
                tensor::Data::Double(weights),
                tensor::Data::Double(gradients),
                tensor::Data::Double(momentum),
                tensor::Data::Double(velocity),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    weights[i][j] -= lr_decay * weights[i][j];
                    let gradient = gradients[i][j];
                    momentum[i][j] = momentum[i][j] * beta1 + gradient * one_minus_beta1;
                    velocity[i][j] =
                        velocity[i][j] * beta2 + gradient * gradient * one_minus_beta2;
                    let m = momentum[i][j] * inv_bc1;
                    let v = velocity[i][j] * inv_bc2;
                    weights[i][j] -= learning_rate * m / (v.sqrt() + epsilon);
                }
            }),
            (
                tensor::Data::Triple(weights),
                tensor::Data::Triple(gradients),
                tensor::Data::Triple(momentum),
                tensor::Data::Triple(velocity),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    for k in 0..weights[i][j].len() {
                        weights[i][j][k] -= lr_decay * weights[i][j][k];
                        let gradient = gradients[i][j][k];
                        momentum[i][j][k] =
                            momentum[i][j][k] * beta1 + gradient * one_minus_beta1;
                        velocity[i][j][k] = velocity[i][j][k] * beta2
                            + gradient * gradient * one_minus_beta2;
                        let m = momentum[i][j][k] * inv_bc1;
                        let v = velocity[i][j][k] * inv_bc2;
                        weights[i][j][k] -= learning_rate * m / (v.sqrt() + epsilon);
                    }
                }
            }),
            _ => panic!("Inconsistent shapes!"),
        };
    }
}

/// RMSprop optimizer.
///
/// # Attributes
///
/// * `learning_rate` - The learning rate of the optimizer.
/// * `alpha` - The alpha of the optimizer.
/// * `epsilon` - The epsilon of the optimizer.
/// * `decay` - The decay of the optimizer.
/// * `momentum` - The momentum of the optimizer.
/// * `centered` - If the optimizer is centered.
/// * `velocity` - The velocity of the optimizer.
/// * `gradient` - The gradient of the optimizer.
/// * `buffer` - The buffer of the optimizer.
#[derive(Clone)]
pub struct RMSprop {
    learning_rate: f32,
    alpha: f32,
    epsilon: f32,
    decay: Option<f32>,
    momentum: Option<f32>,
    centered: bool,

    velocity: Vec<Vec<Vec<tensor::Tensor>>>,
    gradient: Vec<Vec<Vec<tensor::Tensor>>>,
    buffer: Vec<Vec<Vec<tensor::Tensor>>>,
}

impl RMSprop {
    /// Creates a new RMSprop optimizer.
    ///
    /// # Default values
    ///
    /// * `learning_rate` - 0.001
    /// * `alpha` - 0.9
    /// * `epsilon` - 1e-7
    /// * `decay` - None
    /// * `momentum` - None
    /// * `centered` - false
    pub fn create(
        learning_rate: f32,
        alpha: f32,
        epsilon: f32,
        decay: Option<f32>,
        momentum: Option<f32>,
        centered: bool,
    ) -> Optimizer {
        Optimizer::RMSprop(RMSprop {
            learning_rate,
            alpha,
            epsilon,
            decay,
            momentum,
            centered,
            velocity: Vec::new(),
            gradient: Vec::new(),
            buffer: Vec::new(),
        })
    }

    /// Updates the weights of the layer. [Source.](https://pytorch.org/docs/stable/generated/torch.optim.RMSprop.html)
    ///
    /// # Function
    ///
    /// * If `decay` is `Some`, then `gradients += decay * weights (values)`
    /// * `velocity = alpha * velocity + (1 - alpha) * gradients^2`
    /// * `v = velocity`
    /// * If `centered` is `Some`, then `g = alpha * gradient + (1 - alpha) * gradients`
    /// * If `centered` is `Some`, then `v -= g^2`
    /// * If `momentum > 0.0`, then `buffer = momentum * buffer + gradients / (v.sqrt() + epsilon)`
    /// * If `momentum > 0.0`, then `weights (values) -= learning_rate * buffer`
    /// * If `momentum <= 0.0`, then `weights (values) -= learning_rate * gradients / (v.sqrt() + epsilon)`
    ///
    /// # Arguments
    ///
    /// * `layer` - The layer of the network.
    /// * `filter` - The filter of the layer. Always 0 if the layer is not a convolutional layer.
    /// * `bias` - The bias of the layer.
    /// * `stepnr` - The step number of the optimizer.
    /// * `values` - The weights of the layer.
    /// * `gradients` - The gradients of the layer.
    pub fn update(
        &mut self,
        layer: usize,
        filter: usize,
        bias: bool,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        Self::update_layer(
            self.learning_rate,
            self.alpha,
            self.epsilon,
            self.decay,
            self.momentum,
            self.centered,
            &mut self.velocity[layer],
            &mut self.gradient[layer],
            &mut self.buffer[layer],
            filter,
            bias,
            values,
            gradients,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_layer(
        learning_rate: f32,
        alpha: f32,
        epsilon: f32,
        decay: Option<f32>,
        momentum: Option<f32>,
        centered: bool,
        velocity_layer: &mut [Vec<tensor::Tensor>],
        gradient_layer: &mut [Vec<tensor::Tensor>],
        buffer_layer: &mut [Vec<tensor::Tensor>],
        filter: usize,
        bias: bool,
        values: &mut tensor::Tensor,
        gradients: &mut tensor::Tensor,
    ) {
        match (
            &mut values.data,
            &mut gradients.data,
            &mut velocity_layer[filter][bias as usize].data,
            &mut gradient_layer[filter][bias as usize].data,
            &mut buffer_layer[filter][bias as usize].data,
        ) {
            (
                tensor::Data::Single(weights),
                tensor::Data::Single(gradients),
                tensor::Data::Single(velocity),
                tensor::Data::Single(gradient),
                tensor::Data::Single(buffer),
            ) => (0..weights.len()).for_each(|i| {
                if let Some(decay) = decay {
                    gradients[i] += decay * weights[i];
                }
                velocity[i] = alpha * velocity[i] + (1.0 - alpha) * gradients[i].powf(2.0);
                let mut v = velocity[i];
                if centered {
                    gradient[i] = alpha * gradient[i] + (1.0 - alpha) * gradients[i];
                    v -= gradient[i].powf(2.0);
                }

                if let Some(momentum) = momentum.filter(|&m| m > 0.0) {
                    buffer[i] = momentum * buffer[i] + gradients[i] / (v.sqrt() + epsilon);
                    weights[i] -= learning_rate * buffer[i];
                } else {
                    weights[i] -= learning_rate * gradients[i] / (v.sqrt() + epsilon);
                }
            }),
            (
                tensor::Data::Double(weights),
                tensor::Data::Double(gradients),
                tensor::Data::Double(velocity),
                tensor::Data::Double(gradient),
                tensor::Data::Double(buffer),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    if let Some(decay) = decay {
                        gradients[i][j] += decay * weights[i][j];
                    }
                    velocity[i][j] =
                        alpha * velocity[i][j] + (1.0 - alpha) * gradients[i][j].powf(2.0);
                    let mut v = velocity[i][j];
                    if centered {
                        gradient[i][j] = alpha * gradient[i][j] + (1.0 - alpha) * gradients[i][j];
                        v -= gradient[i][j].powf(2.0);
                    }
                    if let Some(momentum) = momentum {
                        buffer[i][j] =
                            momentum * buffer[i][j] + gradients[i][j] / (v.sqrt() + epsilon);
                        weights[i][j] -= learning_rate * buffer[i][j];
                    } else {
                        weights[i][j] -= learning_rate * gradients[i][j] / (v.sqrt() + epsilon);
                    }
                }
            }),
            (
                tensor::Data::Triple(weights),
                tensor::Data::Triple(gradients),
                tensor::Data::Triple(velocity),
                tensor::Data::Triple(gradient),
                tensor::Data::Triple(buffer),
            ) => (0..weights.len()).for_each(|i| {
                for j in 0..weights[i].len() {
                    for k in 0..weights[i][j].len() {
                        if let Some(decay) = decay {
                            gradients[i][j][k] += decay * weights[i][j][k];
                        }
                        velocity[i][j][k] = alpha * velocity[i][j][k]
                            + (1.0 - alpha) * gradients[i][j][k].powf(2.0);
                        let mut v = velocity[i][j][k];
                        if centered {
                            gradient[i][j][k] =
                                alpha * gradient[i][j][k] + (1.0 - alpha) * gradients[i][j][k];
                            v -= gradient[i][j][k].powf(2.0);
                        }
                        if let Some(momentum) = momentum {
                            buffer[i][j][k] = momentum * buffer[i][j][k]
                                + gradients[i][j][k] / (v.sqrt() + epsilon);
                            weights[i][j][k] -= learning_rate * buffer[i][j][k];
                        } else {
                            weights[i][j][k] -=
                                learning_rate * gradients[i][j][k] / (v.sqrt() + epsilon);
                        }
                    }
                }
            }),
            _ => panic!("Inconsistent shapes!"),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assert_eq_data;

    // Helper function to create a simple test case
    fn create_test_case() -> (tensor::Tensor, tensor::Tensor) {
        (
            tensor::Tensor::single(vec![1.0, 2.0]),
            tensor::Tensor::single(vec![0.1, 0.5]),
        )
    }

    #[test]
    fn test_sgd_update() {
        let mut sgd = SGD {
            learning_rate: 0.1,
            decay: Some(0.01),
        };
        let (mut values, mut gradients) = create_test_case();
        let expected = tensor::Tensor::single(vec![0.989, 1.948]);

        sgd.update(&mut values, &mut gradients);

        assert_eq_data!(values.data, expected.data);
    }

    #[test]
    fn test_sgdm_update() {
        let mut sgdm = SGDM {
            learning_rate: 0.1,
            momentum: 0.9,
            dampening: 0.0,
            decay: Some(0.01),
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.5, 0.0])]]],
        };
        let (mut values, mut gradients) = create_test_case();
        let expected = tensor::Tensor::single(vec![0.989, 1.948]);

        sgdm.update(0, 0, false, 1, &mut values, &mut gradients);

        assert_eq_data!(values.data, expected.data);
    }

    #[test]
    fn test_adam_update() {
        let mut adam = Adam {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: Some(0.01),
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.5, 0.0])]]],
            momentum: vec![vec![vec![tensor::Tensor::single(vec![0.2, 0.1])]]],
        };
        let (mut values, mut gradients) = create_test_case();
        let expected = tensor::Tensor::single(vec![0.9999145, 1.9972693]);

        adam.update(0, 0, false, 1, &mut values, &mut gradients);

        assert_eq_data!(values.data, expected.data);
    }

    #[test]
    fn test_adamw_update() {
        let mut adamw = AdamW {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: 0.01,
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.5, 0.0])]]],
            momentum: vec![vec![vec![tensor::Tensor::single(vec![0.2, 0.1])]]],
        };
        let (mut values, mut gradients) = create_test_case();
        let expected = tensor::Tensor::single(vec![0.999905, 1.99718]);

        adamw.update(0, 0, false, 1, &mut values, &mut gradients);

        assert_eq_data!(values.data, expected.data);
    }

    #[test]
    fn test_rmsprop_update() {
        let mut rmsprop = RMSprop {
            learning_rate: 0.01,
            alpha: 0.99,
            epsilon: 1e-8,
            decay: Some(0.01),
            momentum: Some(0.9),
            centered: true,
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.5, 0.01])]]],
            gradient: vec![vec![vec![tensor::Tensor::single(vec![0.2, 0.1])]]],
            buffer: vec![vec![vec![tensor::Tensor::single(vec![0.9, 0.01])]]],
        };
        let (mut values, mut gradients) = create_test_case();
        let expected = tensor::Tensor::single(vec![0.9902701, 1.875477]);

        rmsprop.update(0, 0, false, &mut values, &mut gradients);

        assert_eq_data!(values.data, expected.data);
    }

    #[test]
    fn test_optimizer_enum_update() {
        let mut optimizer = Optimizer::SGD(SGD {
            learning_rate: 0.1,
            decay: Some(0.01),
        });
        let (mut values, mut gradients) = create_test_case();
        let expected = tensor::Tensor::single(vec![0.989, 1.948]);

        optimizer.update(0, 0, false, 1, &mut values, &mut gradients);

        assert_eq_data!(values.data, expected.data);
    }

    #[test]
    fn test_optimizer_display() {
        let sgd = Optimizer::SGD(SGD {
            learning_rate: 0.1,
            decay: Some(0.01),
        });
        assert!(format!("{}", sgd).contains("SGD"));

        let sgdm = Optimizer::SGDM(SGDM {
            learning_rate: 0.1,
            momentum: 0.9,
            dampening: 0.0,
            decay: Some(0.01),
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
        });
        assert!(format!("{}", sgdm).contains("SGDM"));

        let adam = Optimizer::Adam(Adam {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: Some(0.01),
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
            momentum: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
        });
        assert!(format!("{}", adam).contains("Adam"));

        let adamw = Optimizer::AdamW(AdamW {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: 0.01,
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
            momentum: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
        });
        assert!(format!("{}", adamw).contains("AdamW"));

        let rmsprop = Optimizer::RMSprop(RMSprop {
            learning_rate: 0.01,
            alpha: 0.99,
            epsilon: 1e-8,
            decay: Some(0.01),
            momentum: Some(0.9),
            centered: true,
            velocity: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
            gradient: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
            buffer: vec![vec![vec![tensor::Tensor::single(vec![0.0])]]],
        });
        assert!(format!("{}", rmsprop).contains("RMSprop"));
    }
}
