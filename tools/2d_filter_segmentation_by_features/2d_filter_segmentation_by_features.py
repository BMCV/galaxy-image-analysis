import giatools
import numpy as np
import pandas as pd

# Fail early if an optional backend is not available
giatools.require_backend('omezarr')


if __name__ == "__main__":
    tool = giatools.ToolBaseplate()
    tool.add_input_image('labels')
    tool.add_output_image('output')
    tool.parser.add_argument('--features', type=str, required=True)
    tool.parser.add_argument('--rules', type=str, required=True)
    tool.parser.add_argument('--output_qc', type=str, default=None)
    tool.parse_args()

    features = pd.read_csv(tool.args.raw_args.features, delimiter='\t', index_col='label')
    features.columns = features.columns.str.strip()  # remove whitespaces from header names
    rules = pd.read_csv(tool.args.raw_args.rules, delimiter='\t')
    rules.columns = rules.columns.str.strip()  # remove whitespaces from header names
    rules['feature'] = rules['feature'].str.strip()  # remove whitespaces from feature names
    rules_dict = rules.to_dict(orient='records')

    # Statistics for the optional QC output. Removals are counted per unique
    # label, because objects may span multiple processed YX sections.
    rule_stats = [
        dict(feature=rule['feature'], min=rule['min'], max=rule['max'], below_min=0, above_max=0, removed=0)
        for rule in rules_dict
    ]
    label_removals = dict()  # label -> (rule index, 'below_min' | 'above_max') or ('missing', None)
    all_labels = set()

    # Write info to stdout that might be useful to the user if something is not working
    required_rules_columns = frozenset(('feature', 'min', 'max'))
    print('Features:', ', '.join(features.columns))
    if (spurious_rules_columns := frozenset(rules.columns) - required_rules_columns):
        print('Spurious rules columns:', ', '.join(f'"{column}"' for column in spurious_rules_columns))

    # Validate the features, rules, and the input image
    try:
        # Validate the rules
        if (missing_rules_columns := required_rules_columns - frozenset(rules.columns)):
            raise ValueError(f'Missing rules columns: {", ".join(missing_rules_columns)}')
        print('Rules for:', ', '.join(feature_name.strip() for feature_name in rules['feature']))

        # Validate the features
        if (missing_features := frozenset(r['feature'] for r in rules_dict) - (frozenset(features.columns) | set(['label']))):
            raise ValueError(f'Rules require features that are missing: {", ".join(missing_features)}')

        # Validate the input image
        label_image = tool.args.input_images['labels']
        if any(label_image.shape[label_image.axes.index(axis)] > 1 for axis in label_image.axes if axis not in 'ZYX'):
            raise ValueError(f'This tool is not applicable to images with {label_image.original_axes} axes.')

        # Process all YX slices jointly (demands less memory when processing large Zarrs, as opposed to processing ZYX jointly)
        info_lines = list()  # list of lines to be printed to stdout when finished (do not print repeatedly on each iteration)
        for section in tool.run('YX', output_dtype_hint='preserve'):

            # Convert the slice to a NumPy array if it is a Dask array
            labels = section['labels'].data
            if hasattr(labels, 'compute'):
                labels = labels.compute()

            # Iterate all objects in the label map...
            result = labels.copy()
            for label in np.unique(labels):
                if label == 0:
                    continue  # skip the background
                all_labels.add(label)

                mask = (labels == label)
                if label not in features.index:

                    # The label is not in the `features` file
                    match tool.args.params['missing']:
                        case 'remove':
                            result[mask] = 0  # consider this as a manual removal
                            label_removals.setdefault(label, ('missing', None))
                        case 'keep':
                            pass  # keep the object and proceed with the next label
                        case 'fail':
                            raise ValueError(f'No features available for label: {label}')

                # Check the rules for the object
                else:
                    for rule_index, rule in enumerate(rules_dict):
                        feature_name = rule['feature']
                        feature_value = label if feature_name == 'label' else features.loc[label, feature_name]

                        # Keep the object if it passes the rule
                        min_value = rule['min']
                        max_value = rule['max']
                        if feature_value < min_value or feature_value > max_value:
                            info_lines.append(
                                f'Remove object {label} due to {feature_name}={feature_value}, must be in [{min_value}, {max_value}]',
                            )
                            result[mask] = 0
                            side = 'below_min' if feature_value < min_value else 'above_max'
                            label_removals.setdefault(label, (rule_index, side))
                            break  # stop rule checking for current object, proceed with next label

            section['output'] = result
            for line in sorted(set(info_lines)):
                print(line)

        # Write the optional QC output (one row per rule, plus a TOTAL row)
        if tool.args.raw_args.output_qc:
            for rule_index, side in label_removals.values():
                if rule_index != 'missing':
                    rule_stats[rule_index][side] += 1
                    rule_stats[rule_index]['removed'] += 1
            missing_removals = sum(1 for rule_index, _ in label_removals.values() if rule_index == 'missing')
            rows = [dict(row) for row in rule_stats]
            if missing_removals:
                rows.append(dict(feature='(missing features)', min=None, max=None, below_min=0, above_max=0, removed=missing_removals))
            rows.append(dict(
                feature='TOTAL',
                min=None,
                max=None,
                below_min=sum(row['below_min'] for row in rows),
                above_max=sum(row['above_max'] for row in rows),
                removed=sum(row['removed'] for row in rows),
                total_labels=len(all_labels),
                retained_labels=len(all_labels) - len(label_removals),
            ))
            pd.DataFrame(
                rows,
                columns=['feature', 'min', 'max', 'below_min', 'above_max', 'removed', 'total_labels', 'retained_labels'],
            ).astype({
                column: 'Int64' for column in ('below_min', 'above_max', 'removed', 'total_labels', 'retained_labels')
            }).to_csv(tool.args.raw_args.output_qc, sep='\t', index=False)

    except ValueError as err:
        exit(err.args[0])
