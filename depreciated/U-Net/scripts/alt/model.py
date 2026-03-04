from keras import layers, Model

def unet_3d(input_shape=(64, 64, 64, 1), num_classes=5):
    inputs = layers.Input(shape=input_shape)
    
    # Encoder
    # Block 1
    x = layers.Conv3D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.Conv3D(32, 3, activation='relu', padding='same')(x)
    p1 = layers.MaxPool3D(2)(x)
    
    # Block 2
    x = layers.Conv3D(64, 3, activation='relu', padding='same')(p1)
    x = layers.Conv3D(64, 3, activation='relu', padding='same')(x)
    p2 = layers.MaxPool3D(2)(x)
    
    # Bottleneck
    x = layers.Conv3D(128, 3, activation='relu', padding='same')(p2)
    x = layers.Conv3D(128, 3, activation='relu', padding='same')(x)
    
    # Decoder
    # Block 3
    x = layers.UpSampling3D(2)(x)
    x = layers.concatenate([x, x])  # Temporäre Lösung für fehlende Skip-connections
    x = layers.Conv3D(64, 3, activation='relu', padding='same')(x)
    x = layers.Conv3D(64, 3, activation='relu', padding='same')(x)
    
    # Block 4
    x = layers.UpSampling3D(2)(x)
    x = layers.concatenate([x, x])
    x = layers.Conv3D(32, 3, activation='relu', padding='same')(x)
    x = layers.Conv3D(32, 3, activation='relu', padding='same')(x)
    
    # Output
    outputs = layers.Conv3D(num_classes, 1, activation='softmax')(x)
    
    return Model(inputs, outputs)