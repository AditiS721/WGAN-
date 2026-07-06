# 3D Voxel WGAN-GP

A Wasserstein GAN with Gradient Penalty for generating 3D voxel data using TensorFlow/Keras.

## Technical Description

This implementation generates 32×32×32 binary voxel grids using a WGAN-GP architecture with 3D convolutional layers.

### Architecture

**Generator** (357,857 parameters):
- Input: 150-dim latent vector (Gaussian noise)
- Dense(1024) + BatchNorm + ReLU
- Reshape to (4, 4, 4, 16)
- Conv3DTranspose(64) + BatchNorm + ReLU → (8, 8, 8, 64)
- Conv3DTranspose(32) + BatchNorm + ReLU → (16, 16, 16, 32)
- Conv3DTranspose(1) + Tanh → (32, 32, 32, 1)

**Critic** (166,241 parameters):
- Input: (32, 32, 32, 1)
- Conv3D(32) + LeakyReLU(α=0.2) → (16, 16, 16, 32)
- Conv3D(64) + BatchNorm + LeakyReLU → (8, 8, 8, 64)
- Flatten → Dense(1) (no sigmoid)

### Training Parameters

```python
EPOCHS = 100
BATCH_SIZE = 8
N_CRITIC = 5          # Critic updates per generator update
LATENT_DIM = 150
LEARNING_RATE = 0.0001
BETA_1 = 0.5
BETA_2 = 0.9
GP_WEIGHT = 10.0      # Gradient penalty coefficient
```

### Loss Functions

**Wasserstein Loss**: `L = -E[D(real)] + E[D(fake)]`

**Gradient Penalty**: `GP = E[(||∇D(interpolated)||₂ - 1)²]`

**Critic Loss**: `L_critic = -E[D(real)] + E[D(fake)] + 10.0 * GP`

**Generator Loss**: `L_generator = -E[D(fake)]`

### Implementation Details

1. **Data Scaling**: Voxel data normalized to [-1, 1] to match tanh output
2. **Gradient Penalty**: Enforces 1-Lipschitz constraint via interpolation
3. **Optimizer**: Adam with β₁=0.5, β₂=0.9 (WGAN-GP recommended)
4. **Activation Functions**: 
   - Generator: ReLU (hidden), Tanh (output)
   - Critic: LeakyReLU (α=0.2)
5. **Batch Normalization**: Applied after Dense and Conv3DTranspose layers

### Key Functions

```python
def gradient_penalty(critic, real, fake, batch_size):
    # Random interpolation between real and fake samples
    alpha = tf.random.uniform([batch_size, 1, 1, 1, 1], 0.0, 1.0)
    interpolated = alpha * real + (1 - alpha) * fake
    
    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        critic_interpolated = critic(interpolated)
    
    gradients = tape.gradient(critic_interpolated, interpolated)
    gradients_reshaped = tf.reshape(gradients, [batch_size, -1])
    gradient_norm = tf.sqrt(tf.reduce_sum(tf.square(gradients_reshaped), axis=1))
    
    return 10.0 * tf.reduce_mean(tf.square(gradient_norm - 1.0))

def train_wgan(generator, critic, voxel_data, epochs=100, batch_size=8, n_critic=5):
    # Scale data to [-1, 1]
    voxel_data_scaled = voxel_data * 2.0 - 1.0
    
    # Adam optimizers with WGAN-GP settings
    generator_optimizer = Adam(learning_rate=0.0001, beta_1=0.5, beta_2=0.9)
    critic_optimizer = Adam(learning_rate=0.0001, beta_1=0.5, beta_2=0.9)
    
    for epoch in range(epochs):
        # Train critic n_critic times
        for _ in range(n_critic):
            real = voxel_data_scaled[np.random.randint(0, len(voxel_data_scaled), batch_size)]
            fake = generator.predict(np.random.normal(0, 1, (batch_size, 150)))
            
            with tf.GradientTape() as tape:
                critic_loss = -tf.reduce_mean(critic(real)) + tf.reduce_mean(critic(fake))
                critic_loss += gradient_penalty(critic, real, fake, batch_size)
            
            grads = tape.gradient(critic_loss, critic.trainable_variables)
            critic_optimizer.apply_gradients(zip(grads, critic.trainable_variables))
        
        # Train generator
        noise = np.random.normal(0, 1, (batch_size, 150))
        with tf.GradientTape() as tape:
            generator_loss = -tf.reduce_mean(critic(generator(noise)))
        
        grads = tape.gradient(generator_loss, generator.trainable_variables)
        generator_optimizer.apply_gradients(zip(grads, generator.trainable_variables))
```

## Installation

```bash
pip install tensorflow matplotlib numpy
```

## License

MIT
