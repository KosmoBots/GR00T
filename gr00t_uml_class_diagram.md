# GR00T 模型 UML 类图

基于代码分析，以下是GR00T模型的UML类图：

## 🏗️ UML 类图

```mermaid
classDiagram
    %% 主模型类
    class GR00T_N1_5 {
        -config: GR00T_N1_5_Config
        -local_model_path: str
        -backbone: EagleBackbone
        -action_head: FlowmatchingActionHead
        -action_horizon: int
        -action_dim: int
        -compute_dtype: str
        +__init__(config, local_model_path)
        +forward(inputs) BatchFeature
        +get_action(inputs) BatchFeature
        +prepare_input(inputs) Tuple[BatchFeature, BatchFeature]
        +validate_inputs(inputs)
        +validate_data(action_head_outputs, backbone_outputs, is_training)
        +from_pretrained(pretrained_model_name_or_path, **kwargs) GR00T_N1_5
    }

    %% 配置类
    class GR00T_N1_5_Config {
        +model_type: str
        +backbone_cfg: dict
        +action_head_cfg: dict
        +action_horizon: int
        +action_dim: int
        +compute_dtype: str
        +__init__(**kwargs)
    }

    %% 主干网络类
    class EagleBackbone {
        -eagle_model: AutoModel
        -eagle_linear: nn.Linear
        -select_layer: int
        -tune_llm: bool
        -tune_visual: bool
        +__init__(tune_llm, tune_visual, select_layer, reproject_vision, use_flash_attention, load_bf16, eagle_path, project_to_dim)
        +set_trainable_parameters(tune_llm, tune_visual)
        +set_frozen_modules_to_eval_mode()
        +prepare_input(batch) BatchFeature
        +forward_eagle(vl_input) Tuple[Tensor, Tensor]
        +forward(vl_input) BatchFeature
    }

    %% 动作头类
    class FlowmatchingActionHead {
        -config: FlowmatchingActionHeadConfig
        -model: DiT
        -state_encoder: CategorySpecificMLP
        -action_encoder: MultiEmbodimentActionEncoder
        -action_decoder: CategorySpecificMLP
        -future_tokens: nn.Embedding
        -vlln: nn.LayerNorm
        -vl_self_attention: SelfAttentionTransformer
        -position_embedding: nn.Embedding
        -beta_dist: Beta
        -num_timestep_buckets: int
        +__init__(config)
        +set_trainable_parameters(tune_projector, tune_diffusion_model)
        +set_frozen_modules_to_eval_mode()
        +sample_time(batch_size, device, dtype) Tensor
        +prepare_input(batch) BatchFeature
        +process_backbone_output(backbone_output) BatchFeature
        +forward(backbone_output, action_input) BatchFeature
        +get_action(backbone_output, action_input) BatchFeature
    }

    %% 动作头配置类
    class FlowmatchingActionHeadConfig {
        +add_pos_embed: bool
        +model_dtype: str
        +diffusion_model_cfg: dict
        +input_embedding_dim: int
        +backbone_embedding_dim: int
        +hidden_size: int
        +max_seq_len: int
        +action_dim: int
        +action_horizon: int
        +noise_beta_alpha: float
        +noise_beta_beta: float
        +noise_s: float
        +num_timestep_buckets: int
        +num_inference_timesteps: int
        +max_num_embodiments: int
        +tune_projector: bool
        +tune_diffusion_model: bool
        +use_vlln: bool
        +vl_self_attention_cfg: dict
        +num_target_vision_tokens: int
        +__init__(**kwargs)
    }

    %% DiT扩散模型类
    class DiT {
        -timestep_encoder: TimestepEncoder
        -transformer_blocks: nn.ModuleList
        -norm_out: nn.LayerNorm
        -proj_out_1: nn.Linear
        -proj_out_2: nn.Linear
        -attention_head_dim: int
        -inner_dim: int
        -gradient_checkpointing: bool
        +__init__(num_attention_heads, attention_head_dim, output_dim, num_layers, dropout, attention_bias, activation_fn, num_embeds_ada_norm, upcast_attention, norm_type, norm_elementwise_affine, norm_eps, max_num_positional_embeddings, compute_dtype, final_dropout, positional_embeddings, interleave_self_attention, cross_attention_dim)
        +forward(hidden_states, encoder_hidden_states, timestep, encoder_attention_mask, return_all_hidden_states) Tensor
    }

    %% 时间步编码器类
    class TimestepEncoder {
        -time_proj: Timesteps
        -timestep_embedder: TimestepEmbedding
        +__init__(embedding_dim, compute_dtype)
        +forward(timesteps) Tensor
    }

    %% 自适应层归一化类
    class AdaLayerNorm {
        -chunk_dim: int
        -silu: nn.SiLU
        -linear: nn.Linear
        -norm: nn.LayerNorm
        +__init__(embedding_dim, norm_elementwise_affine, norm_eps, chunk_dim)
        +forward(x, temb) Tensor
    }

    %% 基础变换器块类
    class BasicTransformerBlock {
        -dim: int
        -num_attention_heads: int
        -attention_head_dim: int
        -dropout: float
        -cross_attention_dim: int
        -activation_fn: str
        -attention_bias: bool
        -norm_elementwise_affine: bool
        -positional_embeddings: str
        -num_positional_embeddings: int
        -norm_type: str
        -norm1: nn.LayerNorm
        -attn1: Attention
        -norm2: nn.LayerNorm
        -attn2: Attention
        -norm3: nn.LayerNorm
        -ff: FeedForward
        +__init__(dim, num_attention_heads, attention_head_dim, dropout, cross_attention_dim, activation_fn, attention_bias, upcast_attention, norm_elementwise_affine, norm_type, norm_eps, final_dropout, attention_type, positional_embeddings, num_positional_embeddings, ff_inner_dim, ff_bias, attention_out_bias)
        +forward(hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask, temb) Tensor
    }

    %% 多躯体动作编码器类
    class MultiEmbodimentActionEncoder {
        -hidden_size: int
        -num_embodiments: int
        -W1: CategorySpecificLinear
        -W2: CategorySpecificLinear
        -W3: CategorySpecificLinear
        -pos_encoding: SinusoidalPositionalEncoding
        +__init__(action_dim, hidden_size, num_embodiments)
        +forward(actions, timesteps, cat_ids) Tensor
    }

    %% 类别特定线性层类
    class CategorySpecificLinear {
        -num_categories: int
        -W: nn.Parameter
        -b: nn.Parameter
        +__init__(num_categories, input_dim, hidden_dim)
        +forward(x, cat_ids) Tensor
    }

    %% 类别特定MLP类
    class CategorySpecificMLP {
        -num_categories: int
        -layer1: CategorySpecificLinear
        -layer2: CategorySpecificLinear
        +__init__(num_categories, input_dim, hidden_dim, output_dim)
        +forward(x, cat_ids) Tensor
    }

    %% 自注意力变换器类
    class SelfAttentionTransformer {
        -transformer_blocks: nn.ModuleList
        -attention_head_dim: int
        -inner_dim: int
        -gradient_checkpointing: bool
        +__init__(num_attention_heads, attention_head_dim, output_dim, num_layers, dropout, attention_bias, activation_fn, num_embeds_ada_norm, upcast_attention, max_num_positional_embeddings, compute_dtype, final_dropout, positional_embeddings, interleave_self_attention)
        +forward(hidden_states, return_all_hidden_states) Tensor
    }

    %% 策略类
    class Gr00tPolicy {
        -_modality_config: dict
        -_modality_transform: ComposedModalityTransform
        -model_path: Path
        -device: str
        -model: GR00T_N1_5
        -denoising_steps: int
        +__init__(model_path, embodiment_tag, modality_config, modality_transform, denoising_steps, device)
        +get_action(observations) dict
        +get_modality_config() dict
    }

    %% 基础策略抽象类
    class BasePolicy {
        <<abstract>>
        +get_action(observations) dict*
        +get_modality_config() dict*
    }

    %% 数据集类
    class LeRobotSingleDataset {
        -modality_configs: dict
        -video_backend: str
        -video_backend_kwargs: dict
        -transforms: ComposedModalityTransform
        -_dataset_path: Path
        -_dataset_name: str
        -tag: str
        -_metadata: DatasetMetadata
        -_trajectory_ids: np.ndarray
        -_trajectory_lengths: np.ndarray
        -_all_steps: list
        -_modality_keys: dict
        -_delta_indices: dict
        +__init__(dataset_path, modality_configs, embodiment_tag, video_backend, video_backend_kwargs, transforms)
        +__len__() int
        +__getitem__(index) dict
        +get_step_data(trajectory_id, base_index) dict
        +get_trajectory_data(trajectory_id) pd.DataFrame
        +get_video(trajectory_id, key, base_index) np.ndarray
        +get_state_or_action(trajectory_id, modality, key, base_index) np.ndarray
        +get_language(trajectory_id, key, base_index) list[str]
    }

    %% 混合数据集类
    class LeRobotMixtureDataset {
        -datasets: list[LeRobotSingleDataset]
        -dataset_sampling_weights: list[float]
        -balance_dataset_weights: bool
        -balance_trajectory_weights: bool
        -seed: int
        -mode: str
        -_dataset_lengths: np.ndarray
        -_trajectory_sampling_weights: list[np.ndarray]
        -_primary_dataset_indices: np.ndarray
        +__init__(data_mixture, mode, balance_dataset_weights, balance_trajectory_weights, seed, metadata_config)
        +__len__() int
        +__getitem__(index) dict
        +sample_step(index) tuple
        +set_epoch(epoch)
        +update_metadata(metadata_config)
    }

    %% 关系定义
    GR00T_N1_5 --> GR00T_N1_5_Config : uses
    GR00T_N1_5 --> EagleBackbone : contains
    GR00T_N1_5 --> FlowmatchingActionHead : contains
    
    FlowmatchingActionHead --> FlowmatchingActionHeadConfig : uses
    FlowmatchingActionHead --> DiT : contains
    FlowmatchingActionHead --> MultiEmbodimentActionEncoder : contains
    FlowmatchingActionHead --> CategorySpecificMLP : contains
    FlowmatchingActionHead --> SelfAttentionTransformer : contains
    
    DiT --> TimestepEncoder : contains
    DiT --> BasicTransformerBlock : contains
    DiT --> AdaLayerNorm : uses
    
    MultiEmbodimentActionEncoder --> CategorySpecificLinear : contains
    
    CategorySpecificMLP --> CategorySpecificLinear : contains
    
    Gr00tPolicy --> BasePolicy : extends
    Gr00tPolicy --> GR00T_N1_5 : uses
    
    LeRobotMixtureDataset --> LeRobotSingleDataset : contains
```

## 🔗 类关系说明

### **继承关系**
- `Gr00tPolicy` 继承自 `BasePolicy`
- `GR00T_N1_5` 继承自 `PreTrainedModel`
- `FlowmatchingActionHead` 继承自 `nn.Module`

### **组合关系**
- `GR00T_N1_5` 包含 `EagleBackbone` 和 `FlowmatchingActionHead`
- `FlowmatchingActionHead` 包含 `DiT`、编码器和解码器
- `DiT` 包含多个 `BasicTransformerBlock`

### **依赖关系**
- 所有类都依赖配置类进行初始化
- 数据集类提供训练数据
- 策略类使用主模型进行推理

## 📊 关键设计模式

1. **配置模式**: 使用配置类管理模型参数
2. **组合模式**: 主模型组合多个子模块
3. **策略模式**: 通过策略类封装不同的使用方式
4. **工厂模式**: 通过 `from_pretrained` 方法创建模型实例
5. **适配器模式**: 数据集类适配不同的数据格式

这个UML类图展示了GR00T模型的完整类结构和它们之间的关系。
