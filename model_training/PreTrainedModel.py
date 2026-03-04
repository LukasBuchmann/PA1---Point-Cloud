import tensorflow as tf
from tensorflow.keras import regularizers
from tensorflow.keras.layers import Conv1D, Activation
from tensorflow.keras.models import Model

class OrthogonalRegularizer(regularizers.Regularizer):
    """Reference: https://keras.io/examples/vision/pointnet/#build-a-model"""

    def __init__(self, num_features, l2reg=0.001):
        self.num_features = num_features
        self.l2reg = l2reg
        self.identity = tf.eye(num_features)

    def __call__(self, x):
        identity = tf.cast(self.identity, x.dtype)
        x = tf.reshape(x, (tf.shape(x)[0], self.num_features, self.num_features))
        xxt = tf.tensordot(x, x, axes=(2, 2))
        xxt = tf.reshape(
            xxt, (tf.shape(x)[0] * tf.shape(x)[0], self.num_features, self.num_features)
        )
        return tf.reduce_sum(self.l2reg * tf.square(xxt - identity))

    def get_config(self):
        config = {"num_features": self.num_features, "l2reg": self.l2reg}
        return config
    

def get_pretrained_model(leave_n_unfrozen_layers):
    """Load the pretrained model"""

    
    pretrained_model = tf.keras.models.load_model("chair",
                            custom_objects={"OrthogonalRegularizer": OrthogonalRegularizer}
                            )
    segmentation_features_relu = pretrained_model.get_layer('segmentation_features_relu').output
    x = Conv1D(filters=3, kernel_size=1, padding='same', name = "pre_final_layer")(segmentation_features_relu)  # Modify filters to 3 for 3 classes
    x = Activation('softmax', name = "segmentation_head")(x) 


    pretrained_model.input
    new_model  = Model(inputs=pretrained_model.input, outputs=x)

    for layer in new_model.layers[:-leave_n_unfrozen_layers]:
        # Freeze all layers except the last n_unfrozen_layers
        layer.trainable = False
        print(layer.name, "is trainable:", layer.trainable)
    
    return new_model