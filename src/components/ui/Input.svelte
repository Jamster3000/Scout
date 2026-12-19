<script lang="ts">
    type InputType =
        | "text"
        | "email"
        | "password"
        | "number"
        | "search"
        | "tel"
        | "url";

    let {
        label = "",
        type = "text",
        placeholder = "",
        value = $bindable(""),
        error = "",
        helper = "",
        disabled = false,
        readonly = false,
        required = false,
        counter = false,
        maxLength = undefined,
        multiline = false,
        rows = 4,
        min = undefined,
        max = undefined,
        step = undefined,
        id = undefined,
        centerPlaceholder = false,
        ariaLabel = "",
        class: className = "",
        oninput,
        onblur,
        onfocus,
        onkeydown,
    }: {
        label?: string;
        type?: InputType;
        placeholder?: string;
        value?: string;
        error?: string;
        helper?: string;
        disabled?: boolean;
        readonly?: boolean;
        required?: boolean;
        counter?: boolean;
        maxLength?: number;
        multiline?: boolean;
        rows?: number;
        min?: number | string;
        max?: number | string;
        step?: number | string;
        id?: string;
        centerPlaceholder?: boolean;
        ariaLabel?: string;
        class?: string;
        oninput?: (e: Event) => void;
        onblur?: (e: FocusEvent) => void;
        onfocus?: (e: FocusEvent) => void;
        onkeydown?: (e: KeyboardEvent) => void;
    } = $props();

    const fallbackId = $props.id();
    const inputId = $derived(id ?? fallbackId);
</script>

<div class="field {className}">
    {#if label}
        <label for={inputId}>
            {label}
            {#if required}<span class="required">*</span>{/if}
        </label>
    {/if}

    <div
            class="input-wrap"
            class:error={!!error}
            class:disabled
            class:readonly
            class:multiline
            class:center-placeholder={centerPlaceholder}
    >
        {#if multiline}
			<textarea
                    id={inputId}
                    {rows}
                    {placeholder}
                    {disabled}
                    {readonly}
                    {required}
                    maxlength={maxLength}
                    aria-label={ariaLabel || label || undefined}
                    aria-invalid={!!error}
                    bind:value
                    {oninput}
                    {onblur}
                    {onfocus}
                    {onkeydown}
            ></textarea>
        {:else}
            <input
                    id={inputId}
                    {type}
                    {placeholder}
                    {disabled}
                    {readonly}
                    {required}
                    min={type === "number" ? min : undefined}
                    max={type === "number" ? max : undefined}
                    step={type === "number" ? step : undefined}
                    maxlength={maxLength}
                    aria-label={ariaLabel || label || undefined}
                    aria-invalid={!!error}
                    bind:value
                    {oninput}
                    {onblur}
                    {onfocus}
                    {onkeydown}
            />
        {/if}
    </div>

    {#if counter || error || helper}
        <div class="meta">
            {#if error}
                <span class="helper error-text">{error}</span>
            {:else if helper}
                <span class="helper">{helper}</span>
            {:else}
                <span></span>
            {/if}

            {#if counter}
				<span class="counter">
					{value.length}{maxLength !== undefined ? ` / ${maxLength}` : ""}
				</span>
            {/if}
        </div>
    {/if}
</div>

<style>
    .field {
        display: flex;
        flex-direction: column;
        gap: 6px;
        text-align: left;
        width: 100%;
    }

    label {
        font-size: var(--font-small);
        font-weight: 500;
        color: var(--primary-light);
        letter-spacing: 0.5px;
    }

    .field:focus-within label {
        color: var(--primary-very-light);
    }

    .required {
        color: var(--primary-danger);
        margin-left: 2px;
    }

    .input-wrap {
        position: relative;
        display: flex;
        align-items: center;
        background: var(--header-background);
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 7px;
        transition: border-color 0.2s, box-shadow 0.2s, background-color 0.2s;
    }

    .input-wrap:focus-within {
        border-color: var(--primary);
        box-shadow: 0 0 0 3px var(--primary-tint-faint);
    }

    .input-wrap.error {
        border-color: var(--primary-danger);
        box-shadow: 0 0 0 3px var(--primary-danger-tint);
    }

    .input-wrap.disabled {
        opacity: 0.45;
        cursor: not-allowed;
    }

    input,
    textarea {
        flex: 1;
        min-width: 0;
        width: 100%;
        background: transparent;
        border: none;
        outline: none;
        padding: 8px 12px;
        font-size: var(--font-small);
        font-family: var(--main-font);
        color: var(--text-color);
        caret-color: var(--primary-light);
    }

    textarea {
        resize: vertical;
        min-height: 84px;
        line-height: 1.45;
    }

    input::placeholder,
    textarea::placeholder {
        color: var(--primary-very-light);
        opacity: 0.6;
    }

    .center-placeholder input,
    .center-placeholder textarea {
        text-align: center;
    }

    input:disabled,
    textarea:disabled,
    .readonly input,
    .readonly textarea {
        cursor: not-allowed;
    }

    .meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
    }

    .helper {
        font-size: var(--font-xsmall);
        color: var(--primary-very-light);
        line-height: 1.35;
    }

    .error-text {
        color: var(--primary-danger);
    }

    .counter {
        font-size: var(--font-xsmall);
        color: var(--primary-very-light);
        opacity: 0.8;
        white-space: nowrap;
        flex-shrink: 0;
    }
</style>