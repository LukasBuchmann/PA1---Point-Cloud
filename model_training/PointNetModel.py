
from tensorflow.keras import layers, regularizers, initializers, Model, Input
import tensorflow as tf
import numpy as np
def conv_block(x, filters, name, dropout_rate, l2_reg):
    x = layers.Conv1D(
        filters, 
        kernel_size=1, 
        padding="valid", 
        name=f"{name}_conv",
        kernel_regularizer=regularizers.l2(l2_reg)
    )(x)
    x = layers.BatchNormalization(name=f"{name}_batch_norm")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    x = layers.Dropout(dropout_rate, name=f"{name}_dropout")(x)
    return x

# Adjusted mlp_block: Using smaller fully connected layers.
def mlp_block(x, filters, name, dropout_rate, l2_reg):
    x = layers.Dense(
        filters,
        name=f"{name}_dense",
        kernel_regularizer=regularizers.l2(l2_reg)
    )(x)
    x = layers.BatchNormalization(name=f"{name}_batch_norm")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    x = layers.Dropout(dropout_rate, name=f"{name}_dropout")(x)
    return x

# The orthogonal regularizer remains the same.
class OrthogonalRegularizer(regularizers.Regularizer):
    def __init__(self, num_features, l2reg):
        self.num_features = num_features
        self.l2reg = l2reg
        self.identity = tf.eye(num_features)
    def __call__(self, x):
        x = tf.reshape(x, (-1, self.num_features, self.num_features))
        xxt = tf.linalg.matmul(x, x, transpose_b=True)
        xxt = tf.reshape(xxt, (-1, self.num_features, self.num_features))
        return tf.reduce_sum(self.l2reg * tf.square(xxt - self.identity))
    
    def get_config(self):
        # Ensure that the key name matches the constructor argument name
        return {
            "num_features": self.num_features,
            "l2reg": self.l2reg  # Match this with the constructor argument
        }
# Adjusted transformation_net: Reducing depth and using fewer filters.
def transformation_net(inputs, num_features, name, l2_reg, dropout_rate):
    # Reduce to 2 conv layers instead of 3.
    x = conv_block(inputs, filters=64, name=f"{name}_1", dropout_rate=dropout_rate, l2_reg=l2_reg)
    x = conv_block(x, filters=128, name=f"{name}_2", dropout_rate=dropout_rate, l2_reg=l2_reg)
    x = mlp_block(x, filters=1024, name=f"{name}_1_1", dropout_rate=dropout_rate, l2_reg=l2_reg)
    x = layers.GlobalMaxPool1D()(x)
    x = mlp_block(x, filters=512, name=f"{name}_1_2", dropout_rate=dropout_rate, l2_reg=l2_reg)
    x = mlp_block(x, filters=256, name=f"{name}_2_1", dropout_rate=dropout_rate, l2_reg=l2_reg)
    return layers.Dense(
        num_features * num_features,
        kernel_initializer="zeros",
        bias_initializer=initializers.Constant(np.eye(num_features).flatten()),
        activity_regularizer=OrthogonalRegularizer(num_features, l2_reg),
        name=f"{name}_final"
    )(x)

def transformation_block(inputs, num_features, name, l2_reg, dropout_rate):
    transformed_features = transformation_net(inputs, num_features, name, l2_reg, dropout_rate)
    transformed_features = layers.Reshape((num_features, num_features))(transformed_features)
        # Use tf.matmul instead of Dot
    def matmul_fn(x):
        return tf.matmul(x[0], x[1])
    
    return layers.Lambda(matmul_fn, name=f"{name}_matmul")([inputs, transformed_features])

# Adjusted get_shape_segmentation_model: lower model capacity overall.
def get_point_net_model(num_points, num_classes, l2_reg, dropout_rate):
    input_points = Input(shape=(None, 3), name="input_points")
    
    # Use a simpler transformation block.
    transformed_inputs = transformation_block(input_points, num_features=3, name="input_transformation_block", l2_reg=l2_reg, dropout_rate=dropout_rate)
    
    # Use reduced filters in convolution blocks:
    features_64 = conv_block(transformed_inputs, filters=66, name="features_32",dropout_rate=dropout_rate, l2_reg=l2_reg)
    features_128_1 = conv_block(features_64, filters=128, name="features_64_1",dropout_rate=dropout_rate, l2_reg=l2_reg)
    features_128_2 = conv_block(features_128_1, filters=128, name="features_64_2",dropout_rate=dropout_rate, l2_reg=l2_reg)
    
    transformed_features = transformation_block(features_128_2, num_features=128, name="transformed_features", l2_reg=l2_reg, dropout_rate=dropout_rate)
    
    features_512 = conv_block(transformed_features, filters=512, name="features_128", l2_reg=l2_reg, dropout_rate=dropout_rate)
    features_2048 = conv_block(features_512, filters=2048, name="pre_maxpool_block", l2_reg=l2_reg, dropout_rate=dropout_rate)
    
    global_features = layers.MaxPool1D(pool_size=num_points, name="global_features")(features_2048)
    global_features = tf.tile(global_features, [1, num_points, 1])
    
    # Concatenate fewer features to simplify the segmentation head.
    segmentation_input = layers.Concatenate(name="segmentation_input")([
        features_64,
        features_128_1,
        features_128_2,
        transformed_features,
        features_512,
        global_features,
    ])
    
    segmentation_features = conv_block(segmentation_input, filters=128, name="segmentation_features", l2_reg=l2_reg, dropout_rate=dropout_rate)
    outputs = layers.Conv1D(num_classes, kernel_size=1, activation="softmax", name="segmentation_head")(segmentation_features)
    return Model(input_points, outputs, name = "pointnet_segmentation")