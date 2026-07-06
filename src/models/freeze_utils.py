def freeze_by_name_substring(model, substrings):

    frozen_count = 0
    for name, param in model.named_parameters():
        if any(sub in name for sub in substrings):
            param.requires_grad = False
            frozen_count += 1
    print(f"Заморожено параметров: {frozen_count}")
    return model


def count_trainable_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Обучаемых параметров: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")
    return trainable, total
