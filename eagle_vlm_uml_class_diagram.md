# Eagle VLM UML 类图

基于对Eagle VLM代码的分析，以下是Eagle VLM的UML类图：

## 🏗️ UML 类图

```mermaid
classDiagram
    %% 基础配置类
    class Eagle2_5_VLConfig {
        +model_type: str
        +is_composition: bool
        +sub_configs: dict
        +vision_config: SiglipVisionConfig
        +text_config: Qwen2Config
        +use_backbone_lora: int
        +use_llm_lora: int
        +pad2square: bool
        +select_layer: int
        +force_image_size: int
        +downsample_ratio: float
        +template: str
        +dynamic_image_size: bool
        +use_thumbnail: bool
        +loss_version: str
        +min_dynamic_tiles: int
        +max_dynamic_tiles: int
        +mlp_checkpoint: bool
        +initializer_range: float
        +_attn_implementation: str
        +image_token_index: int
        +use_pixel_shuffle: bool
        +mlp_connector_layers: int
        +__init__(vision_config, text_config, ...)
    }

    %% 预训练模型基类
    class Eagle2_5_VLPreTrainedModel {
        +config_class: Eagle2_5_VLConfig
        +base_model_prefix: str
        +main_input_name: str
        +supports_gradient_checkpointing: bool
        +_no_split_modules: list
        +_skip_keys_device_placement: str
        +_supports_flash_attn_2: bool
        +_supports_cache_class: bool
        +_supports_static_cache: bool
        +_supports_quantized_cache: bool
        +_supports_sdpa: bool
        +_init_weights(module)
    }

    %% 主要Eagle VLM模型
    class Eagle2_5_VLForConditionalGeneration {
        +config_class: Eagle2_5_VLConfig
        +vision_model: SiglipVisionModel
        +language_model: Qwen3ForCausalLM
        +mlp1: nn.Sequential
        +patch_size: int
        +num_image_token: int
        +select_layer: int
        +downsample_ratio: float
        +loss_version: str
        +mlp_checkpoint: bool
        +use_pixel_shuffle: bool
        +mlp_connector_layers: int
        +image_token_index: int
        +neftune_alpha: float
        +use_llm_lora: int
        +__init__(config, vision_model, language_model)
        +check_forward_kwargs()
        +wrap_backbone_lora(r, lora_alpha, lora_dropout)
        +wrap_llm_lora(r, lora_alpha, lora_dropout)
        +get_vision_features(pixel_values, image_sizes)
        +get_image_features(pixel_values, image_sizes)
        +forward(input_ids, attention_mask, pixel_values, image_sizes, position_ids, past_key_values, inputs_embeds, labels, use_cache, output_attentions, output_hidden_states, return_dict)
        +generate(input_ids, pixel_values, image_sizes, **kwargs)
    }

    %% 视觉模型
    class SiglipVisionModel {
        +config: SiglipVisionConfig
        +embeddings: SiglipVisionEmbeddings
        +encoder: SiglipEncoder
        +post_layernorm: nn.LayerNorm
        +__init__(config)
        +forward(pixel_values, output_attentions, output_hidden_states, return_dict)
    }

    %% 语言模型
    class Qwen3ForCausalLM {
        +config: Qwen3Config
        +model: Qwen3Model
        +lm_head: nn.Linear
        +__init__(config)
        +forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, labels, use_cache, output_attentions, output_hidden_states, return_dict)
        +generate(input_ids, **kwargs)
    }

    %% RADIO模型
    class RADIOModel {
        +config: RADIOConfig
        +patch_embed: PatchEmbed
        +pos_embed: nn.Parameter
        +blocks: nn.ModuleList
        +norm: nn.LayerNorm
        +head: nn.Linear
        +__init__(config)
        +forward(x)
    }

    %% RADIO配置
    class RADIOConfig {
        +model_type: str
        +patch_size: int
        +embed_dim: int
        +depth: int
        +num_heads: int
        +mlp_ratio: float
        +qkv_bias: bool
        +drop_rate: float
        +attn_drop_rate: float
        +drop_path_rate: float
        +norm_layer: str
        +init_values: float
        +class_token: bool
        +global_pool: str
        +__init__(**kwargs)
    }

    %% Flash注意力
    class FlashAttention {
        +softmax_scale: float
        +dropout_p: float
        +__init__(softmax_scale, attention_dropout, device, dtype)
        +forward(qkv, key_padding_mask, causal, cu_seqlens, max_s, need_weights)
    }

    %% 图像处理器
    class Eagle2_5_VLImageProcessor {
        +size: dict
        +do_resize: bool
        +do_rescale: bool
        +do_normalize: bool
        +image_mean: list
        +image_std: list
        +do_pad: bool
        +do_thumbnail: bool
        +do_align_long_axis: bool
        +do_convert_rgb: bool
        +__init__(size, do_resize, do_rescale, do_normalize, image_mean, image_std, do_pad, do_thumbnail, do_align_long_axis, do_convert_rgb)
        +preprocess(images, return_tensors, **kwargs)
        +postprocess(outputs, **kwargs)
    }

    %% 处理器
    class Eagle2_5_VLProcessor {
        +image_processor: Eagle2_5_VLImageProcessor
        +tokenizer: AutoTokenizer
        +__init__(image_processor, tokenizer)
        +__call__(text, images, return_tensors, **kwargs)
        +batch_decode(token_ids, skip_special_tokens, clean_up_tokenization_spaces, **kwargs)
        +decode(token_ids, skip_special_tokens, clean_up_tokenization_spaces, **kwargs)
    }

    %% EagleBackbone封装
    class EagleBackbone {
        -eagle_model: Eagle2_5_VLForConditionalGeneration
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

    %% 关系定义
    Eagle2_5_VLForConditionalGeneration --> Eagle2_5_VLPreTrainedModel : extends
    Eagle2_5_VLForConditionalGeneration --> Eagle2_5_VLConfig : uses
    Eagle2_5_VLForConditionalGeneration --> SiglipVisionModel : contains
    Eagle2_5_VLForConditionalGeneration --> Qwen3ForCausalLM : contains
    Eagle2_5_VLForConditionalGeneration --> RADIOModel : contains (optional)
    
    Eagle2_5_VLConfig --> RADIOConfig : uses (optional)
    
    EagleBackbone --> Eagle2_5_VLForConditionalGeneration : uses
    
    Eagle2_5_VLProcessor --> Eagle2_5_VLImageProcessor : contains
    Eagle2_5_VLProcessor --> AutoTokenizer : contains
    
    RADIOModel --> RADIOConfig : uses
    RADIOModel --> FlashAttention : uses
```

## 🔗 类关系说明

### **继承关系**
- `Eagle2_5_VLForConditionalGeneration` 继承自 `Eagle2_5_VLPreTrainedModel`
- `Eagle2_5_VLPreTrainedModel` 继承自 `PreTrainedModel`

### **组合关系**
- `Eagle2_5_VLForConditionalGeneration` 包含 `SiglipVisionModel` 和 `Qwen3ForCausalLM`
- `EagleBackbone` 封装 `Eagle2_5_VLForConditionalGeneration`
- `Eagle2_5_VLProcessor` 包含图像处理器和分词器

### **依赖关系**
- 所有模型类都依赖配置类进行初始化
- RADIO模型可选使用Flash注意力机制

## 📊 关键设计模式

1. **组合模式**: Eagle VLM组合视觉和语言模型
2. **策略模式**: 支持不同的视觉模型（SigLIP/RADIO）
3. **适配器模式**: EagleBackbone适配Eagle VLM到GR00T系统
4. **工厂模式**: 根据配置创建不同的模型组件
5. **装饰器模式**: LoRA微调包装

## 🎯 核心特性

- **多模态融合**: 视觉+语言特征融合
- **可插拔架构**: 支持不同的视觉和语言模型
- **高效注意力**: Flash Attention支持
- **微调支持**: LoRA微调机制
- **动态图像**: 支持动态图像尺寸处理

这个UML类图展示了Eagle VLM的完整架构和各个组件之间的关系。
